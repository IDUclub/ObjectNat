"""Masks on a regular grid: rasterizing polygons and land cover, width filters, connected parts."""

from typing import NamedTuple

import geopandas as gpd
import numpy as np
import shapely
from pyproj import CRS, Transformer
from scipy import ndimage

from objectnat._rust import cells_within, rasterize_footprints  # pylint: disable=no-name-in-module
from objectnat.methods.ecology.scales import STEP
from objectnat.methods.utils.raster import label_zones

EIGHT = np.ones((3, 3))  # cells that touch at a corner are connected

TREE_STEP = 8  # metres between the trees of a row


class Grid(NamedTuple):
    """South-up grid: cell ``(j, i)`` starts at ``x0 + i * cell``, ``y0 + j * cell``."""

    x0: float
    y0: float
    cell: float
    nx: int
    ny: int
    max_workers: int | None = None


def cover(geometries, grid: Grid) -> np.ndarray:
    """True in the cells whose centre is covered by any of the polygons."""
    parts = shapely.get_parts(np.asarray([g for g in geometries if g is not None], dtype=object))
    parts = parts[(shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)]
    if parts.size == 0:
        return np.zeros((grid.ny, grid.nx), dtype=bool)
    rings, owner = shapely.get_rings(parts, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[:-1] == ring[1:]
    origin = np.array([grid.x0, grid.y0, grid.x0, grid.y0])
    segments = np.ascontiguousarray(np.hstack([xy[:-1][same], xy[1:][same]]) - origin)
    found = rasterize_footprints(
        segments,
        owner[ring[:-1][same]].astype(np.int64),
        np.zeros(len(parts)),
        (0.0, 0.0, float(grid.cell), grid.nx, grid.ny),
    )
    return found >= 0


def sample(raster, classes, grid: Grid, crs) -> np.ndarray:
    """True in the cells whose centre falls on one of the ``classes`` of a categorical ``Raster`` in any CRS."""
    values, (a, _, west, _, e, north), raster_crs = raster
    x = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.cell
    y = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.cell
    hit = np.isin(values, classes)
    rows, cols = hit.shape
    found = np.zeros((grid.ny, grid.nx), dtype=bool)
    if CRS.from_user_input(raster_crs) == CRS.from_user_input(crs):
        col, row = np.floor((x - west) / a).astype(int), np.floor((y - north) / e).astype(int)
        in_row, in_col = (row >= 0) & (row < rows), (col >= 0) & (col < cols)
        found[np.ix_(in_row, in_col)] = hit[np.ix_(row[in_row], col[in_col])]
        return found
    transformer = Transformer.from_crs(crs, raster_crs, always_xy=True)
    for start in range(0, grid.ny, 256):
        there = transformer.transform(*np.meshgrid(x, y[start : start + 256]))
        col, row = np.floor((there[0] - west) / a), np.floor((there[1] - north) / e)
        ok = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        found[start : start + 256][ok] = hit[row[ok].astype(int), col[ok].astype(int)]
    return found


def disc(radius: float, cell: float) -> np.ndarray:
    """Footprint of a circle in cells."""
    k = int(round(radius / cell))
    y, x = np.ogrid[-k : k + 1, -k : k + 1]
    return x * x + y * y <= k * k


def within(mask: np.ndarray, metres: float, cell: float, max_workers=None) -> np.ndarray:
    """True in the cells at most ``metres`` from ``mask``; nowhere when the mask is empty."""
    return cells_within(mask, int(metres / cell * (metres / cell) + 1e-9), n_threads=max_workers)


def opened(mask: np.ndarray, width: float, cell: float, max_workers=None) -> np.ndarray:
    """The parts of ``mask`` at least ``width`` wide."""
    core = ~within(np.pad(~mask, 1, constant_values=True), width / 2, cell, max_workers)[1:-1, 1:-1]
    return within(core, width / 2, cell, max_workers)


def coarse(mask: np.ndarray) -> np.ndarray:
    """Share of ``mask`` in every routing cell."""
    ny, nx = mask.shape[0] // STEP, mask.shape[1] // STEP
    return mask[: ny * STEP, : nx * STEP].reshape(ny, STEP, nx, STEP).mean(axis=(1, 3))


def patches(mask: np.ndarray, least_ha: float, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Labels of the connected parts of ``mask`` from ``least_ha`` up, the largest first, and their areas."""
    label, n = ndimage.label(mask, structure=EIGHT)
    area = np.bincount(label.ravel(), minlength=n + 1) * cell**2 / 1e4
    area[0] = -1  # the background is no patch, whatever the threshold
    order = np.zeros(n + 1, dtype=int)
    keep = np.flatnonzero(area >= least_ha)
    keep = keep[np.argsort(-area[keep])]
    order[keep] = np.arange(1, len(keep) + 1)
    return order[label], area[keep]


def open_water(land_cover, mapped: np.ndarray, grid: Grid, crs) -> np.ndarray:
    """Seas and lakes of the land cover that no polygon shows: OpenStreetMap has the sea only as a coastline."""
    seen = sample(land_cover, (80,), grid, crs) & ~mapped
    rim = 3 * land_cover.transform[0] if CRS.from_user_input(land_cover.crs).is_projected else 30.0
    # Cells along the banks of mapped water are only its rough edge in the raster.
    lakes = patches(seen & ~within(mapped, rim, grid.cell, grid.max_workers), 4, grid.cell)[0] > 0
    return seen & within(lakes, rim, grid.cell, grid.max_workers)


def outline(mask: np.ndarray, grid: Grid, at=(slice(0, None), slice(0, None))):
    """Polygon of a mask that is the window ``at`` of the grid."""
    corner = (grid.x0 + (at[1].start or 0) * grid.cell, grid.y0 + (at[0].start or 0) * grid.cell)
    return label_zones(mask.astype(np.uint8), corner, grid.cell).get(1, shapely.MultiPolygon())


def single_trees(trees, crs) -> gpd.GeoDataFrame:
    """Points of single trees and of tree rows, every ``TREE_STEP`` metres."""
    if trees is None:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    parts = shapely.get_parts(trees.to_crs(crs).geometry.array)
    kinds = shapely.get_type_id(parts)
    rows = parts[kinds == 1]
    count = np.ceil(shapely.length(rows) / TREE_STEP).astype(int)
    row = np.repeat(np.arange(len(rows)), count)
    metres = (np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)) * TREE_STEP
    points = np.r_[parts[kinds == 0], shapely.line_interpolate_point(rows[row], metres)]
    return gpd.GeoDataFrame(geometry=points, crs=crs)
