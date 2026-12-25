"""Prepare open water polygons and calculate basin currents."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import shapely as sh
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from objectnat._rust import water_currents  # pylint: disable=no-name-in-module

from ._graph import inside_of


def sea_from_coast(coast, domain, reach=15000.0):
    """Trace faces closed by the territory, with sea on the right of the directed coast."""
    lines = sh.get_parts(sh.line_merge(sh.multilinestrings(sh.get_parts(coast)), directed=True))
    cut = sh.get_parts(sh.intersection(lines, domain))
    cut = cut[sh.get_type_id(cut) == 1]
    ends = sh.get_coordinates(sh.boundary(cut))
    if len(ends) > 1:
        paired = cKDTree(ends).query(ends, k=2)[0][:, 1] < 1
        ends = ends[~paired]
    loose = sh.points(ends)
    edge = sh.boundary(domain)
    distance = sh.distance(loose, edge)
    links = sh.shortest_line(loose[(distance > 0) & (distance < reach)], edge)
    noded = sh.union_all([*cut, *links, edge])
    faces = sh.get_parts(sh.polygonize(sh.get_parts(noded)))

    xy, owner = sh.get_coordinates(cut, return_index=True)
    adjacent = owner[1:] == owner[:-1]
    start, end = xy[:-1][adjacent], xy[1:][adjacent]
    delta = end - start
    lengths = np.hypot(*delta.T)
    long = lengths > 1
    lengths, delta, mid = lengths[long], delta[long], (start[long] + end[long]) / 2
    offset = np.column_stack([delta[:, 1], -delta[:, 0]]) / lengths[:, None]
    offset *= np.minimum(lengths / 4, 2)[:, None]

    votes = np.zeros(len(faces))
    for side in (1, -1):
        point, face = inside_of(sh.points(mid + side * offset), faces)
        np.add.at(votes, face, side * lengths[point])
    return faces[votes > 0]


def dissolve_water(polygons, *, max_workers=None):
    """Dissolve touching water polygons smaller than 50 km²."""
    large = sh.area(polygons) > 5e7
    rest = polygons[~large]
    a, b = sh.STRtree(rest).query(rest, predicate="intersects")
    graph = sparse.coo_matrix((np.ones(len(a)), (a, b)), (len(rest),) * 2)
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    alone = np.bincount(labels)[labels] == 1
    order = np.flatnonzero(~alone)
    order = order[np.argsort(labels[order], kind="stable")]
    split = np.flatnonzero(np.diff(labels[order])) + 1
    groups = np.split(rest[order], split) if len(order) else []
    with ThreadPoolExecutor(max_workers=max_workers or os.cpu_count() or 1) as pool:
        joined = list(pool.map(sh.union_all, groups))
    parts = sh.get_parts(np.r_[polygons[large], rest[alone], np.asarray(joined, dtype=object)])
    return parts[sh.get_type_id(parts) == 3]


def open_water_polygons(water, sea, *, open_width, min_area):
    """Select wide inland water and keep the coastline-defined sea to the domain edge."""
    radius = open_width / 2
    large = water[sh.area(water) > min_area]
    simplified = sh.simplify(large, 20)
    core = sh.buffer(sh.buffer(simplified, -radius, quad_segs=4), radius * 1.15, quad_segs=4)
    keep = ~sh.is_empty(core)
    core = sh.make_valid(sh.intersection(sh.make_valid(simplified[keep]), core[keep]))
    inland = sh.difference(sh.union_all(core), sh.union_all(sea))
    parts = sh.get_parts(inland)
    parts = parts[(sh.get_type_id(parts) == 3) & (sh.area(parts) > min_area)]
    return np.r_[parts, sea], np.r_[np.zeros(len(parts), bool), np.ones(len(sea), bool)]


def basin_depths(bodies, water: gpd.GeoDataFrame):
    """Use supplied mean depths, weighted by their overlapping area."""
    defaults = 3 * (sh.area(bodies) / 1e6) ** 0.2
    if "mean_depth" not in water:
        return defaults
    depth = np.asarray(water.mean_depth, dtype=float)
    valid = np.isfinite(depth) & (depth > 0)
    polygons, depth = water.geometry.array[valid], depth[valid]
    body, water_id = sh.STRtree(polygons).query(bodies, predicate="intersects")
    area = sh.area(sh.intersection(bodies[body], polygons[water_id]))
    weight = np.bincount(body, area, minlength=len(bodies))
    total = np.bincount(body, area * depth[water_id], minlength=len(bodies))
    return np.divide(total, weight, out=defaults, where=weight > 0)


@dataclass(frozen=True)
class BasinGrid:  # pylint: disable=too-many-instance-attributes
    """Depth, currents and locations of river mouths on a south-first grid."""

    step: float
    x0: float
    y0: float
    wet: np.ndarray
    depth: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    level: np.ndarray
    taps: np.ndarray

    def nearest(self, point):
        """Index of the closest wet cell in the packed grid."""
        rows, cols = np.nonzero(self.wet)
        x = self.x0 + (cols + 0.5) * self.step
        y = self.y0 + (rows + 0.5) * self.step
        return np.hypot(x - point.x, y - point.y).argmin()


def _wet_grid(polygon, step):
    x0, y0, x1, y1 = polygon.bounds
    x0, y0 = np.floor(x0 / step) * step - step, np.floor(y0 / step) * step - step
    nx, ny = int((x1 - x0) / step) + 3, int((y1 - y0) / step) + 3
    x, y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * step, y0 + (np.arange(ny) + 0.5) * step)
    sh.prepare(polygon)
    wet = sh.contains_xy(polygon, x, y)
    if not wet.any():
        point = polygon.representative_point()
        wet[int((point.y - y0) / step), int((point.x - x0) / step)] = True
    labels, _ = ndimage.label(wet)
    return x0, y0, x, y, labels == np.bincount(labels[wet]).argmax()


def basin_grid(polygon, taps, *, sea, mean_depth, domain, wind, coriolis, open_step, mixed_layer, max_workers=None):
    """Build a grid and solve for its depth-averaged currents."""
    area = polygon.area
    step = open_step if open_step is not None else (500.0 if area > 5e8 else (250.0 if area > 5e7 else 100.0))
    x0, y0, x, y, wet = _wet_grid(polygon, step)
    distance = ndimage.distance_transform_edt(wet)
    profile = 1 - np.exp(-distance / (0.35 * distance.max()))
    depth = np.where(wet, np.maximum(profile * mean_depth / profile[wet].mean(), 0.5), 0.0)
    depth = np.minimum(depth, mixed_layer)
    rows, cols = np.nonzero(wet)
    nearest = cKDTree(np.column_stack([x[wet], y[wet]])).query(taps[:, :2])[1]
    inflow = np.zeros(wet.shape)
    np.add.at(inflow, (rows[nearest], cols[nearest]), taps[:, 2])
    level = np.zeros(wet.shape, bool)
    if sea:
        ring = wet & (distance < 1.6)
        level[ring] = sh.dwithin(sh.points(x[ring], y[ring]), sh.boundary(domain), 1.6 * step)
        if not level.any():
            level.ravel()[distance.argmax()] = True
    else:
        inflow[wet] -= inflow.sum() / wet.sum()
    speed = np.hypot(*wind)
    drag = (0.8 + 0.065 * speed) * 1e-3
    stress = tuple(1.25 / 1000 * drag * speed * wind)
    qx, qy, _, _ = water_currents(
        depth, inflow, level, step, stress, coriolis, 2.5e-3, 0.05, 120.0, 1e-3, n_threads=max_workers
    )
    return BasinGrid(step, x0, y0, wet, depth, qx, qy, level, nearest)
