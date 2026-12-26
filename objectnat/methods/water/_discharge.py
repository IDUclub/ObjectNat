"""Estimate runoff, flow direction and lowland river hydraulics."""

import numpy as np
import pandas as pd
import shapely as sh
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from objectnat import config
from objectnat._rust import water_widths  # pylint: disable=no-name-in-module

from ._graph import inside_of


def mapped_widths(reaches, water, *, max_workers=None):
    """Measure the median cross section where polygons cover more than half the samples."""
    if reaches.empty or water.size == 0:
        return np.full(len(reaches), np.nan)
    count = np.clip(np.ceil(reaches.length_meter / 100).to_numpy(dtype=int), 1, 25)
    reach = np.repeat(np.arange(len(count)), count)
    fraction = (np.arange(len(reach)) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[reach]
    geometry = reaches.geometry.array[reach]
    epsilon = np.minimum(20 / np.maximum(sh.length(geometry), 1), 0.05)
    points = sh.line_interpolate_point(geometry, fraction, normalized=True)
    previous = sh.line_interpolate_point(geometry, np.maximum(fraction - epsilon, 0), normalized=True)
    following = sh.line_interpolate_point(geometry, np.minimum(fraction + epsilon, 1), normalized=True)
    delta = sh.get_coordinates(following) - sh.get_coordinates(previous)
    delta /= np.maximum(np.hypot(*delta.T), 1e-9)[:, None]
    normals = np.column_stack([-delta[:, 1], delta[:, 0]])
    coords = sh.get_coordinates(points)

    samples, _ = inside_of(points, water)
    samples = np.unique(samples)
    xy, ring = sh.get_coordinates(sh.get_rings(water), return_index=True)
    adjacent = ring[1:] == ring[:-1]
    segments = np.column_stack([xy[:-1][adjacent], xy[1:][adjacent]])
    low, high = coords.min(axis=0) - 2500, coords.max(axis=0) + 2500
    near = (np.maximum(segments[:, :2], segments[:, 2:]) > low).all(axis=1)
    near &= (np.minimum(segments[:, :2], segments[:, 2:]) < high).all(axis=1)
    widths = np.full(len(reach), np.nan)
    widths[samples] = water_widths(
        coords[samples], normals[samples], segments[near], 250.0, 1250.0, n_threads=max_workers
    )
    medians = pd.Series(widths).groupby(reach).median().to_numpy()
    seen = np.bincount(reach[np.isfinite(widths)], minlength=len(count)) / count
    return np.where(seen > 0.5, medians, np.nan)


def _catchments(reaches, land, step, max_workers):
    """Find the land area in km² closest to each reach, within 6 km."""
    if sh.is_empty(land) or reaches.empty:
        return np.zeros(len(reaches))
    x0, y0, x1, y1 = land.bounds
    x, y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    sh.prepare(land)
    inside = sh.contains_xy(land, x, y)
    coords, owner = sh.get_coordinates(sh.segmentize(reaches.geometry.array, step / 2), return_index=True)
    distance, nearest = cKDTree(coords).query(
        np.column_stack([x[inside], y[inside]]), distance_upper_bound=6000, workers=max_workers or -1
    )
    return np.bincount(owner[nearest[np.isfinite(distance)]], minlength=len(reaches)) * step**2 / 1e6


def _outlets(nodes, u, v, border):
    size = len(nodes)
    graph = sparse.coo_matrix((np.ones(len(u)), (u, v)), (size, size))
    count, component = sparse.csgraph.connected_components(graph, directed=False)
    outgoing, incoming = np.bincount(u, minlength=size), np.bincount(v, minlength=size)
    outlets = nodes.sea.to_numpy().copy()
    terminal = (outgoing == 0) & (incoming > 0)
    if border is not None:
        outlets |= terminal & (nodes.body.to_numpy() < 0) & sh.covers(border, nodes.geometry.array)
    has_outlet = np.zeros(count, bool)
    has_outlet[component[outlets]] = True
    ends = terminal & ((incoming == 1) | (nodes.body.to_numpy() >= 0))
    outlets |= ends & ~has_outlet[component]
    has_outlet[component[outlets]] = True
    # A reversed segment can create a false terminal inside a chain.
    # Prefer real endpoints, then use one node per remaining component.
    rest = np.flatnonzero(~has_outlet[component])
    fallback = pd.Series(rest).groupby(component[rest]).last().to_numpy()
    outlets[fallback] = True
    return outlets


def _solve(u, v, conductance, source, free):
    """Solve for heads with reduced conductance against the mapped direction."""
    size = len(source)
    strength = conductance.copy()
    for _ in range(12):
        matrix = sparse.coo_matrix(
            (np.r_[strength, strength, -strength, -strength], (np.r_[u, v, u, v], np.r_[u, v, v, u])),
            (size, size),
        ).tocsr()[free][:, free]
        head = np.zeros(size)
        if len(free):
            factor = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
            head[free] = factor.solve(source[free])
        delta = head[u] - head[v]
        discharge = strength * delta
        updated = np.where(discharge < -1e-9, conductance * 1e-3, np.where(delta >= 0, conductance, strength))
        if np.array_equal(updated, strength):
            break
        strength = updated
    return discharge


def discharges(nodes, reaches, land, *, runoff, gauges, widths, border, catchment_step, max_workers=None):
    """Assign runoff to reach heads, then apply each gauge adjustment in order."""
    u, v = reaches.u.to_numpy(), reaches.v.to_numpy()
    outlets = _outlets(nodes, u, v, border)
    free = np.flatnonzero(~outlets)
    area = _catchments(reaches, land, catchment_step, max_workers)
    source = np.bincount(u, area * runoff * 1e-3, minlength=len(nodes))
    conductance = widths**1.5 / np.sqrt(np.maximum(reaches.length_meter.to_numpy(), 1))
    discharge = _solve(u, v, conductance, source, free)
    if gauges is not None and not gauges.empty:
        ids, distances = sh.STRtree(reaches.geometry.array).query_nearest(
            gauges.geometry.array, return_distance=True, all_matches=False
        )
        positions = np.argsort(ids[0])
        for i in positions:
            gauge, reach = ids[:, i]
            if distances[i] > 2000:
                config.logger.warning(f"Gauge {gauges.index[gauge]!r} is more than 2 km from the nearest reach")
            node = u[reach] if discharge[reach] >= 0 else v[reach]
            source[node] += gauges.discharge.iloc[gauge] - abs(discharge[reach])
            discharge = _solve(u, v, conductance, source, free)
        if reaches.empty:
            config.logger.warning("Gauges cannot be applied because there are no river reaches")
    return discharge, outlets


def hydraulics(discharge, mapped):
    """Return width, depth, speed and dispersion from the lowland river formula."""
    flow = np.maximum(np.abs(discharge), 0.005)
    usual = 7 * np.sqrt(flow)
    width = np.where(np.isfinite(mapped), np.maximum(mapped, 1), usual)
    slope = np.clip(1e-3 * flow**-0.33, 3e-5, 5e-3)
    depth = np.maximum((0.035 * flow / (width * np.sqrt(slope))) ** 0.6, 0.27 * flow**0.3)
    depth = np.maximum(depth, np.where(width > 4 * usual, 1.5, 0))
    velocity = flow / (width * depth)
    shear = np.sqrt(9.81 * depth * slope)
    dispersion = np.clip(0.011 * velocity**2 * width**2 / (depth * shear), 0.05, 1500)
    return width, depth, velocity, dispersion
