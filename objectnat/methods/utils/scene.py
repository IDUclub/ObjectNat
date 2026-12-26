"""2.5D scene shared by insolation and 3D visibility: buildings with heights on optional terrain, in a local
metric CRS, as walls with absolute roof heights for ObjectNat's Rust kernels."""

import os
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from objectnat import config

from .buildings import STOREY_HEIGHT, building_heights
from .inputs import is_metric, read_area, read_layer
from .raster import Raster

logger = config.logger

TerrainInput = Raster | gpd.GeoDataFrame | str | os.PathLike | tuple
TERRAIN_CELL = 5.0  # m, of terrain given as polygons
MAX_TERRAIN_CELLS = 20_000_000
_REACH_CLIP_ENABLED = True


class Scene(NamedTuple):
    """Buildings on terrain in ``local_crs`` with wall tops, optionally at both segment endpoints.

    Details-mode ``volumes`` has one polygon per row, retaining its input index label and parent label,
    relative ``B``, ``E``, ``H``, absolute ``base``, mesher ``used_shape`` and ``status``. ``owner`` indexes
    these rows. ``boundary_walls`` indexes facade pieces in ``segments`` with outward ``boundary_normals``.
    ``undersides`` uses the roof mesher's XY/ring/polygon offsets and absolute bottom heights;
    ``roof_faces`` retains absolute XYZ coordinates, face offsets and volume owners for inspection.
    ``trees`` holds optional packed crowns for insolation; visibility kernels ignore them.
    All optional fields default to None for existing callers.
    """

    local_crs: object
    blds: gpd.GeoDataFrame
    building_height: np.ndarray
    base: np.ndarray
    terrain_grid: tuple | None
    segments: np.ndarray
    tops: np.ndarray
    owner: np.ndarray  # building of every wall
    volumes: gpd.GeoDataFrame | None = None
    bottoms: np.ndarray | None = None
    undersides: tuple | None = None
    boundary_walls: np.ndarray | None = None  # None in meshed scenes: extracted lazily for facade receivers
    boundary_normals: np.ndarray | None = None
    roof_faces: tuple | None = None
    trees: np.ndarray | None = None  # insolation-only packed crowns; visibility kernels ignore these

    def ground_at(self, xy: np.ndarray) -> np.ndarray:
        if self.terrain_grid is None:
            return np.zeros(len(xy))
        return np.nan_to_num(sample_terrain(self.terrain_grid, xy), nan=0.0)


def prepare_scene(
    buildings, area, terrain, default_height,
    building_details: bool = False, default_roof_angle: float = 30.0,
    *, storey_height: float = STOREY_HEIGHT, reach=None, max_workers=None, _context=None, _facade_reach=False,
) -> Scene:  # fmt: skip
    """Prepare buildings on terrain in a local metric CRS.

    ``building_details=False`` retains the original flat-roof scene. With True, optional S3DB tags
    describe parts, raised bottoms and roof meshes; ``default_roof_angle`` supplies missing slopes in
    degrees. See :func:`get_insolation` for the tags, inheritance rules and supported shapes.

    Parameters
    ----------
    reach : tuple or None, keyword-only
        Optional ``(local_area_geometry, minimum_sun_tangent)``. None keeps the full scene.
        Heights and the complete terrain grid provide the conservative receiver lower bound.
    max_workers : int or None, keyword-only
        Threads of the roof mesher. None uses all cores.
    _context : tuple or None, keyword-only
        Internal precomputed local CRS and terrain grid, reused when sampling the sun before meshing.
    _facade_reach : bool, keyword-only
        Include whole target footprints and the outward window offset in the receiver region.
    """
    local_crs, terrain_grid = terrain_context(buildings, area, terrain) if _context is None else _context

    blds = read_layer(buildings, "buildings", crs=local_crs, kinds=("Polygon",))
    if building_details:
        from objectnat.methods.utils._building_details import detailed_scene  # pylint: disable=import-outside-toplevel

        return detailed_scene(
            local_crs,
            blds,
            terrain_grid,
            storey_height,
            default_height,
            default_roof_angle,
            reach=reach,
            facade_reach=_facade_reach,
            max_workers=max_workers,
        )
    building_height = building_heights(blds, default_height, storey_height=storey_height)
    ok = ~np.isnan(building_height)
    if not ok.all():
        logger.warning(f"{int((~ok).sum())} buildings without a height are left out; set default_height to keep them")
    blds, building_height = blds[ok], building_height[ok]
    if terrain_grid is not None:
        points = shapely.get_coordinates(blds.representative_point().values)
        base = np.nan_to_num(sample_terrain(terrain_grid, points), nan=0.0)
    else:
        base = np.zeros(len(blds))
    if reach is not None and _REACH_CLIP_ENABLED:
        keep = _reach_mask(
            blds,
            base + building_height,
            base,
            terrain_grid,
            reach,
            facade=_facade_reach,
        )
        blds, building_height, base = blds.iloc[np.flatnonzero(keep)], building_height[keep], base[keep]
    # imported here: the visibility package itself builds on this module
    from objectnat.methods.visibility._native import (  # pylint: disable=import-outside-toplevel
        geometries_to_segments,
    )

    segments, _, owner = geometries_to_segments(blds.geometry.values, return_owner=True)
    tops = (base + building_height)[owner] if len(segments) else np.empty(0)
    owner = np.asarray(owner if len(segments) else np.empty(0), dtype=np.int64)
    return Scene(local_crs, blds, building_height, base, terrain_grid, segments, tops, owner)


def terrain_context(buildings, area, terrain):
    """Local metric CRS (that of a terrain raster in metres, else a UTM zone) and the terrain grid or ``None``."""
    if not isinstance(buildings, (gpd.GeoDataFrame, gpd.GeoSeries)):
        raise TypeError(f"buildings must be a GeoDataFrame, not {type(buildings).__name__}")
    if buildings.crs is None:
        raise ValueError("buildings must have a CRS")
    if terrain is None:
        return _estimate_local_crs(buildings, area, None), None
    if isinstance(terrain, gpd.GeoDataFrame):
        local_crs = _estimate_local_crs(buildings, area, terrain)
        return local_crs, _rasterize_terrain(terrain, "height", TERRAIN_CELL, local_crs)
    raster = read_terrain(terrain)
    if not is_metric(raster.crs):
        raster = raster.to_crs(_estimate_local_crs(buildings, area, None))
    return raster.crs, _terrain_grid(raster.values, raster.transform)


def read_terrain(terrain) -> Raster:
    """Terrain heights in any accepted form as a :class:`Raster` in their own CRS."""
    if isinstance(terrain, gpd.GeoDataFrame):
        return Raster.from_polygons(terrain, "height", cell_size=TERRAIN_CELL)
    if isinstance(terrain, tuple):
        if len(terrain) != 3:
            raise ValueError("terrain tuple must be (heights, transform, crs)")
        raster = Raster(*terrain)
    elif isinstance(terrain, (str, os.PathLike)):
        raster = Raster.from_file(terrain)
    else:
        raise TypeError("terrain must be a Raster, a path of a raster file or polygons with the column 'height'")
    if raster.crs is None:
        raise ValueError("terrain must have a CRS")
    transform = tuple(float(v) for v in tuple(raster.transform)[:6])
    return Raster(np.asarray(raster.values, dtype=float), transform, gpd.GeoSeries(crs=raster.crs).crs)


def _bbox_distance(bounds, envelope):
    """Lower bound on geometry distance from distances between enclosing rectangles."""
    dx = np.maximum(np.maximum(bounds[..., 0] - envelope[2], envelope[0] - bounds[..., 2]), 0)
    dy = np.maximum(np.maximum(bounds[..., 1] - envelope[3], envelope[1] - bounds[..., 3]), 0)
    return np.hypot(dx, dy)


def _area_touching(polygons, bounds, area, envelope):
    """Exact intersection only for polygons whose boxes overlap the area envelope."""
    candidates = (bounds[:, 0] <= envelope[2]) & (bounds[:, 2] >= envelope[0])
    candidates &= (bounds[:, 1] <= envelope[3]) & (bounds[:, 3] >= envelope[1])
    touching = np.zeros(len(polygons), dtype=bool)
    touching[candidates] = shapely.intersects(polygons[candidates], area)
    return touching


def _reach_mask(blds, tops, base, terrain_grid, reach, *, groups=None, parent_geometries=None, facade=False):
    """Keep independent flat rows or whole detailed groups within conservative solar reach.

    Rectangle distances underestimate true distances. The global height shortcut deliberately
    keeps all rows when the largest reach covers the input extent, even if shorter rows could
    individually be discarded. Neither shortcut can remove a relevant obstruction.
    """
    keep = np.ones(len(blds), dtype=bool)
    if not _REACH_CLIP_ENABLED or reach is None or len(blds) == 0:
        return keep
    area, tangent = reach
    if area.is_empty or not np.isfinite(tangent) or tangent <= 0:
        return keep
    envelope = np.asarray(area.bounds)
    z_min = min(0.0, float(np.min(base)))
    if terrain_grid is not None:
        terrain = terrain_grid[0]
        finite = terrain[np.isfinite(terrain)]
        if finite.size:
            z_min = min(z_min, float(finite.min()))
    bound_max = max(float(np.max(tops)) - z_min, 0) / tangent * (1 + 1e-9) + 1.0
    total = blds.total_bounds
    # Farthest x and y displacements occur together at one of the rectangle's corners.
    # Using the area envelope here is sufficient: the facade envelope can only be larger.
    farthest_x = max(envelope[0] - total[0], total[2] - envelope[2], 0)
    farthest_y = max(envelope[1] - total[1], total[3] - envelope[3], 0)
    if np.all(np.isfinite(total)) and np.hypot(farthest_x, farthest_y) <= bound_max:
        logger.debug(f"Building reach clip: {len(keep)}/{len(keep)} rows kept (global bound)")
        return keep

    polygons = np.asarray(blds.geometry, dtype=object)
    bounds = shapely.bounds(polygons)
    touching = _area_touching(polygons, bounds, area, envelope)
    parent_bounds = None
    if parent_geometries is not None:
        parents = np.asarray(parent_geometries, dtype=object)
        parent_bounds = shapely.bounds(parents)
        touching |= _area_touching(parents, parent_bounds, area, envelope)
    if groups is None:
        group, n = None, len(blds)
        group_touching, group_top = touching, tops
    else:
        # _volume_rows already computed parent IDs; no spatial parent search here.
        _, group = np.unique(groups, return_inverse=True)
        n = int(group.max()) + 1
        group_touching = np.zeros(n, dtype=bool)
        np.logical_or.at(group_touching, group, touching)
        group_top = np.full(n, -np.inf)
        np.maximum.at(group_top, group, tops)
    if facade:
        # All windows lie within target bounds expanded by their 0.1 m outward offset.
        # Enclose that region and area directly, avoiding polygon unions and buffering.
        targets = group_touching if group is None else group_touching[group]
        if targets.any():
            target_bounds = bounds[targets]
            envelope = np.array(
                [
                    min(envelope[0], target_bounds[:, 0].min() - 0.101),
                    min(envelope[1], target_bounds[:, 1].min() - 0.101),
                    max(envelope[2], target_bounds[:, 2].max() + 0.101),
                    max(envelope[3], target_bounds[:, 3].max() + 0.101),
                ]
            )
    distance = _bbox_distance(bounds, envelope)
    if parent_bounds is not None:
        distance = np.minimum(distance, _bbox_distance(parent_bounds, envelope))
    if group is None:
        group_distance = distance
    else:
        group_distance = np.full(n, np.inf)
        np.minimum.at(group_distance, group, distance)
    bound = np.maximum(group_top - z_min, 0) / tangent * (1 + 1e-9) + 1.0
    group_keep = group_touching | (group_distance <= bound) | ~np.isfinite(group_top) | ~np.isfinite(group_distance)
    keep = group_keep if group is None else group_keep[group]
    logger.debug(f"Building reach clip: {int(group_keep.sum())}/{n} groups, {int(keep.sum())}/{len(keep)} rows kept")
    return keep


def _estimate_local_crs(buildings, area, terrain):
    """UTM zone of the first non-empty input among buildings, area and terrain polygons."""
    candidates = [buildings]
    if isinstance(area, (gpd.GeoDataFrame, gpd.GeoSeries)):
        candidates.append(area)
    elif area is not None:
        candidates.append(gpd.GeoSeries([area], crs=buildings.crs))
    if terrain is not None:
        candidates.append(terrain)
    for frame in candidates:
        if len(frame) and not frame.is_empty.all():
            return frame.estimate_utm_crs()
    raise ValueError("Nothing to compute: the territory and the buildings are empty")


def area_geometry(area, blds, buildings_crs, local_crs):
    """The territory in the local CRS; without one, the bounding box of the buildings."""
    if area is None:
        return shapely.box(*blds.total_bounds) if len(blds) else shapely.Polygon()
    return read_area(area, "territory", shapely_crs=buildings_crs, crs=local_crs)


def _rasterize_terrain(terrain: gpd.GeoDataFrame, column: str, cell: float, local_crs, name="terrain") -> tuple:
    """Cell-centre grid ``(z, x0, y0, sx, sy)`` from terrain polygons with heights (highest where they
    overlap, NaN where none covers a cell)."""
    if terrain.crs is None:
        raise ValueError(f"{name} must have a CRS")
    if column not in terrain.columns:
        raise ValueError(f"{name} must have the column {column!r}; Raster.from_polygons reads other columns")
    polys = terrain.to_crs(local_crs)
    polys = polys[polys.geom_type.isin(["Polygon", "MultiPolygon"]) & ~polys.is_empty]
    values = pd.to_numeric(polys[column], errors="coerce").to_numpy(dtype=float)
    polys, values = polys[~np.isnan(values)], values[~np.isnan(values)]
    if polys.empty:
        raise ValueError(f"{name} have no polygons with a value")
    minx, miny, maxx, maxy = polys.total_bounds
    cell = float(cell)
    cells = ((maxx - minx) / cell + 1) * ((maxy - miny) / cell + 1)
    if cells > MAX_TERRAIN_CELLS:
        cell *= float(np.sqrt(cells / MAX_TERRAIN_CELLS))
        logger.warning(f"{name} are large; rasterizing them with {cell:.1f} m cells")
    nx = max(int(np.ceil((maxx - minx) / cell)), 2)
    ny = max(int(np.ceil((maxy - miny) / cell)), 2)
    xs = minx + cell / 2 + np.arange(nx) * cell
    ys = miny + cell / 2 + np.arange(ny) * cell
    centres = shapely.points(np.tile(xs, ny), np.repeat(ys, nx))
    point_idx, poly_idx = shapely.STRtree(polys.geometry.values).query(centres, predicate="within")
    z = np.full(nx * ny, np.nan)
    np.fmax.at(z, point_idx, values[poly_idx])
    return z.reshape(ny, nx), xs[0], ys[0], cell, cell


def _terrain_grid(heights: np.ndarray, transform) -> tuple:
    """Cell-centre grid ``(z, x0, y0, sx, sy)`` with rows going north, from a north-up raster."""
    a, b, c, d, e, f = transform
    if b != 0 or d != 0:
        raise ValueError("rotated terrain rasters are not supported")
    if heights.ndim != 2 or min(heights.shape) < 2:
        raise ValueError("terrain must be a 2-D array of at least 2 x 2 cells")
    z = heights
    x0, sx = c + a / 2, a
    if e < 0:
        z = z[::-1]
        y0, sy = f + e * (heights.shape[0] - 0.5), -e
    else:
        y0, sy = f + e / 2, e
    if sx < 0:
        z = z[:, ::-1]
        x0, sx = c + a * (heights.shape[1] - 0.5), -sx
    return np.ascontiguousarray(z, dtype=float), x0, y0, sx, sy


def complete_terrain(terrain_grid) -> tuple:
    """The terrain grid with missing heights filled from the nearest known ones."""
    z, x0, y0, sx, sy = terrain_grid
    known = np.isfinite(z)
    if not known.any():
        raise ValueError("terrain has no heights")
    if not known.all():
        nearest = distance_transform_edt(~known, sampling=(sy, sx), return_distances=False, return_indices=True)
        z = z[tuple(nearest)]
    return np.ascontiguousarray(z, dtype=float), x0, y0, sx, sy


def warn_outside_terrain(terrain_grid, xy: np.ndarray) -> None:
    """Warn when some of the points lie outside the terrain, where the heights of its edge are used."""
    z, x0, y0, sx, sy = terrain_grid
    ny, nx = z.shape
    low, high = (x0 - sx / 2, y0 - sy / 2), (x0 + (nx - 0.5) * sx, y0 + (ny - 0.5) * sy)
    outside = float(np.mean((xy < low).any(axis=1) | (xy > high).any(axis=1))) if len(xy) else 0.0
    if outside > 0:
        logger.warning(f"terrain does not cover {outside:.0%} of the result; the heights of its edge are used there")


def sample_terrain(terrain_grid, xy: np.ndarray, *, clamp: bool = False) -> np.ndarray:
    """Bilinear terrain heights at points, as the Rust kernels sample them. Outside the grid NaN or, with ``clamp``, the
    height of its nearest edge."""
    z, x0, y0, sx, sy = terrain_grid
    ny, nx = z.shape
    fx, fy = (xy[:, 0] - x0) / sx, (xy[:, 1] - y0) / sy
    if clamp:
        fx, fy = np.clip(fx, 0, nx - 1), np.clip(fy, 0, ny - 1)
    out = np.full(len(xy), np.nan)
    ok = (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
    i = np.minimum(np.floor(fx[ok]).astype(int), nx - 2)
    j = np.minimum(np.floor(fy[ok]).astype(int), ny - 2)
    tx, ty = fx[ok] - i, fy[ok] - j
    out[ok] = (
        (1 - tx) * (1 - ty) * z[j, i]
        + tx * (1 - ty) * z[j, i + 1]
        + (1 - tx) * ty * z[j + 1, i]
        + tx * ty * z[j + 1, i + 1]
    )
    return out


def grid_north_azimuth(local_crs, lon: float, lat: float) -> float:
    """Azimuth of grid north measured clockwise from true north (meridian convergence), in degrees.

    ``grid = true - convergence`` turns a true azimuth into the azimuth on the map, ``true = grid + convergence`` back.
    """
    to_local = Transformer.from_crs(4326, local_crs, always_xy=True)
    (xa, xb), (ya, yb) = to_local.transform([lon, lon], [lat, lat + 0.001])
    return -float(np.degrees(np.arctan2(xb - xa, yb - ya)))  # the way north on the map leans to the other side


def kernel_scene(scene: Scene, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Walls, roof tops and terrain keyword arguments of the Rust kernels in coordinates shifted by ``shift``."""
    segments = scene.segments.copy()
    if len(segments):
        segments[:, :2] -= shift
        segments[:, 2:] -= shift
    kwargs = {}
    if scene.terrain_grid is not None:
        z, tx0, ty0, sx, sy = scene.terrain_grid
        kwargs = {"terrain": np.ascontiguousarray(z), "terrain_grid": (tx0 - shift[0], ty0 - shift[1], sx, sy)}
    if scene.bottoms is not None:
        kwargs["bottoms"] = np.ascontiguousarray(scene.bottoms, dtype=float)
    if scene.undersides is not None:
        xy, rings, polys, z = scene.undersides
        kwargs.update(
            under_xy=np.ascontiguousarray(xy - shift, dtype=float),
            under_ring_offsets=rings,
            under_poly_offsets=polys,
            under_z=z,
        )
    return np.ascontiguousarray(segments, dtype=float), np.ascontiguousarray(scene.tops, dtype=float), kwargs
