"""Vector features and terrain derivatives from cell-centred data."""

from dataclasses import dataclass
from numbers import Real

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay, QhullError  # pylint: disable=no-name-in-module

from objectnat._rust import grid_contours, triangle_contours  # pylint: disable=no-name-in-module

from .inputs import read_area, read_layer
from .raster import GRID_ATTR, MAX_LABEL, Raster, label_zones, rasterize
from .scene import read_terrain


@dataclass
class _Surface:
    values: np.ndarray
    crs: CRS
    transform: tuple | None = None
    xy: np.ndarray | None = None
    output_crs: CRS | None = None


def _read_raster(data, *, categorical=False):
    if not isinstance(data, tuple):
        raise TypeError("data must be a Raster, a (values, transform, crs) tuple or a point GeoDataFrame")
    if len(data) != 3:
        raise ValueError("data tuple must contain values, transform and crs")
    values, transform, crs = data
    dtype = object if categorical and not isinstance(values, np.ndarray) else None
    values = np.asarray(values, dtype=dtype)
    if values.ndim != 2 or not values.size:
        raise ValueError("values must be a non-empty two-dimensional array")
    transform = np.asarray(transform, dtype=float)
    if transform.shape not in ((6,), (9,)) or not np.isfinite(transform).all():
        raise ValueError("transform must have six finite affine coefficients")
    transform = tuple(transform[:6])
    a, b, _, d, e, _ = transform
    if b or d:
        raise ValueError("rotated or sheared grids are not supported")
    if not a or not e:
        raise ValueError("cell sizes must be non-zero")
    if crs is None:
        raise ValueError("data must have a CRS")
    return Raster(values, transform, CRS.from_user_input(crs))


def _read_points(data, column):
    data = read_layer(data, "data (points)", kinds=("Point",))
    if column is None or column not in data:
        raise ValueError("column must name a value column of the points")
    if data.empty or not (data.geom_type == "Point").all():
        raise ValueError("data must contain non-empty points")
    if not np.isfinite(shapely.get_coordinates(data.geometry.array)).all():
        raise ValueError("data point coordinates must be finite")
    return data


def _surface(data, column, smooth):
    if isinstance(data, gpd.GeoDataFrame):
        data = _read_points(data, column)
        if GRID_ATTR not in data.attrs:
            if smooth:
                raise ValueError("smooth is only supported on a regular grid")
            values = data[column].to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(values)
            xy = shapely.get_coordinates(data.geometry.array)[finite]
            return _Surface(values[finite], data.crs, xy=xy)
        raster = _read_raster(rasterize(data, column))
        output_crs = data.crs
    else:
        if column is not None:
            raise ValueError("column is only used with a point GeoDataFrame")
        raster = _read_raster(data)
        output_crs = raster.crs
    values = np.ascontiguousarray(raster.values, dtype=float)
    if smooth:
        valid = np.isfinite(values)
        total = gaussian_filter(np.where(valid, values, 0.0), smooth, mode="nearest")
        weight = gaussian_filter(valid.astype(float), smooth, mode="nearest")
        values = np.divide(total, weight, out=np.full(values.shape, np.nan), where=valid)
    return _Surface(values, raster.crs, raster.transform, output_crs=output_crs)


def _nonnegative(value, name):
    if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _levels(levels, step, base, finite):
    if (levels is None) == (step is None):
        raise ValueError("pass exactly one of levels or step")
    if levels is not None:
        levels = np.asarray(levels, dtype=float)
        if levels.ndim != 1 or not levels.size or not np.isfinite(levels).all():
            raise ValueError("levels must be a non-empty sequence of finite numbers")
        return np.r_[-np.inf, np.unique(levels), np.inf]
    _nonnegative(step, "step")
    if step == 0 or not isinstance(base, Real) or not np.isfinite(base):
        raise ValueError("step must be positive and base must be finite")
    if not finite.size:
        return np.array([], dtype=float)
    low, high = float(finite.min()), float(finite.max())
    first, last = (np.floor((value - base) / step) for value in (low, high))
    if not np.isfinite([first, last]).all():
        raise ValueError("step is too small for the range of values")
    first, last = int(first), int(last) + 1
    first -= int(base + first * step > low)
    last += int(base + last * step <= high)
    bounds = base + np.arange(first, last + 1, dtype=float) * step
    if not np.isfinite(bounds).all() or np.any(bounds[1:] <= bounds[:-1]):
        raise ValueError("step cannot resolve distinct finite levels in the range of values")
    return bounds


def _triangle_mesh(surface):
    xy = surface.xy
    if len(xy) < 3:
        raise ValueError("scattered points need at least three non-collinear locations")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("scattered point locations must be unique")
    try:
        mesh = Delaunay(xy)
    except QhullError as exc:
        raise ValueError("scattered points must span a two-dimensional area") from exc
    # The neighbour of side i -> (i + 1) % 3 is opposite vertex (i + 2) % 3.
    exterior = (mesh.neighbors[:, [2, 0, 1]] == -1) @ np.array([1, 2, 4])
    return np.column_stack((mesh.simplices, exterior)).astype(np.uintp)


def _trace(surface, levels, rings, max_workers):
    if surface.xy is not None:
        faces = _triangle_mesh(surface)
        return triangle_contours(surface.xy, surface.values, faces, levels, rings, n_threads=max_workers)
    return grid_contours(surface.values, levels, rings, n_threads=max_workers)


def _paths(constructor, coordinates, offsets):
    indices = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return constructor(coordinates, indices=indices)


def _line_geometry(coordinates, offsets):
    if len(offsets) == 2:
        return shapely.LineString(coordinates)
    return shapely.multilinestrings(_paths(shapely.linestrings, coordinates, offsets))


def _hole_owners(shells, holes):
    # A point on the hole ring avoids matching a nested island inside the hole.
    # Test the whole hole only when the probe is on the candidate's boundary.
    probes = shapely.get_point(holes, 0)
    hole_index, shell_index = shapely.STRtree(shells).query(probes)
    candidates = shells[shell_index]
    points = probes[hole_index]
    shapely.prepare(shells)
    inside = shapely.contains(candidates, points)
    touching = ~inside & shapely.covers(candidates, points)
    inside[touching] = shapely.covers(candidates[touching], shapely.polygons(holes[hole_index[touching]]))
    hole_index, shell_index = hole_index[inside], shell_index[inside]
    order = np.lexsort((shapely.area(shells)[shell_index], hole_index))
    hole_index, shell_index = hole_index[order], shell_index[order]
    first = np.r_[True, hole_index[1:] != hole_index[:-1]] if len(hole_index) else slice(None)
    return hole_index[first], shell_index[first]


def _ring_geometry(coordinates, offsets):
    if len(offsets) == 1:
        return shapely.Polygon()
    rings = _paths(shapely.linearrings, coordinates, offsets)
    exterior = shapely.is_ccw(rings)
    shells, holes = rings[exterior], rings[~exterior]
    polygons = shapely.polygons(shells)
    if len(holes) and len(shells):
        hole_index, shell_index = _hole_owners(polygons, holes)
        if len(hole_index):
            grouped = np.r_[shells, holes[hole_index]]
            indices = np.r_[np.arange(len(shells)), shell_index]
            order = np.argsort(indices, kind="stable")
            polygons = shapely.polygons(grouped[order], indices=indices[order])
    return shapely.multipolygons(polygons) if len(polygons) != 1 else polygons[0]


def _band_rows(surface, bounds, finite, max_workers):
    low, high = finite.min(), finite.max()
    start = bounds.searchsorted(low, side="right") - 1
    stop = bounds.searchsorted(high, side="right") + 1
    active = bounds[start:stop]
    for lower, upper, (coords, offsets) in zip(active[:-1], active[1:], _trace(surface, active, True, max_workers)):
        yield lower, upper, _ring_geometry(coords, offsets)


def _parts(geometry, kind):
    if geometry.is_empty:
        return
    if isinstance(geometry, kind):
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _parts(part, kind)


def _features(rows, names, surface, mask, minimum, *, polygons):
    frame = gpd.GeoDataFrame(list(rows), columns=[*names, "geometry"], geometry="geometry", crs=surface.crs)
    if surface.transform is not None and not frame.empty:
        a, _, c, _, e, f = surface.transform
        frame.geometry = shapely.transform(frame.geometry.array, lambda xy: xy * [a, e] + [c, f])
    crs = surface.output_crs or surface.crs
    if crs != surface.crs:
        frame = frame.to_crs(crs)
    geoms = frame.geometry.array
    invalid = ~shapely.is_valid(geoms)
    if invalid.any():
        repaired = np.asarray(geoms).copy()
        if polygons:
            repaired[invalid] = shapely.make_valid(repaired[invalid], method="structure", keep_collapsed=False)
        else:
            repaired[invalid] = shapely.make_valid(repaired[invalid])
        frame.geometry = repaired
    if mask is not None:
        cut = read_area(mask, "mask", shapely_crs=crs, crs=crs)
        if cut.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("mask must contain polygons")
        frame.geometry = shapely.intersection(frame.geometry.array, cut)
    kind, multipart = (
        (shapely.Polygon, shapely.MultiPolygon)
        if polygons
        else (
            shapely.LineString,
            shapely.MultiLineString,
        )
    )
    geometries = []
    indices = []
    for i, geom in enumerate(frame.geometry):
        if geom.is_empty:
            continue
        if not minimum and isinstance(geom, (kind, multipart)):
            indices.append(i)
            geometries.append(geom)
            continue
        parts = [p for p in _parts(geom, kind) if (p.area if polygons else p.length) >= minimum]
        if parts:
            indices.append(i)
            geometries.append(parts[0] if len(parts) == 1 else multipart(parts))
    result = frame.iloc[indices].reset_index(drop=True)
    result.geometry = shapely.orient_polygons(geometries) if polygons else geometries
    return result


def get_isolines(
    data, *, column=None, levels=None, step=None, base=0.0, smooth=0.0, min_length=0.0, mask=None, max_workers=None
):
    """Trace lines of equal value from a raster or scattered points.

    Args:
        data: Raster, ``(values, transform, crs)`` tuple or point GeoDataFrame.
        column: Numeric value column for point input.
        levels: Finite values to trace. Pass either ``levels`` or ``step``.
        step: Positive interval between levels of the form ``base + k * step``.
        base: Reference value for equally spaced levels.
        smooth: Gaussian sigma in cells for raster values. Zero skips smoothing.
        min_length: Minimum length of each line after clipping, in CRS units.
        mask: Polygon GeoDataFrame, GeoSeries or geometry in the data CRS to clip the lines to.
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        GeoDataFrame with ``level`` and ``geometry``, one line or multiline per non-empty level.

    Examples:
        >>> raster = ([[0, 1], [0, 1]], (10, 0, 0, 0, -10, 20), "EPSG:32636")
        >>> lines = get_isolines(raster, levels=[0.5])
    """
    _nonnegative(smooth, "smooth")
    _nonnegative(min_length, "min_length")
    surface = _surface(data, column, smooth)
    finite = surface.values[np.isfinite(surface.values)]
    bounds = _levels(levels, step, base, finite)
    active = bounds[(bounds > finite.min()) & (bounds <= finite.max())] if finite.size else bounds[:0]
    traces = _trace(surface, active, False, max_workers) if len(active) or surface.xy is not None else []
    rows = [(level, _line_geometry(coords, offsets)) for level, (coords, offsets) in zip(active, traces) if len(coords)]
    return _features(rows, ["level"], surface, mask, min_length, polygons=False)


def get_isopolygons(
    data, *, column=None, levels=None, step=None, base=0.0, smooth=0.0, min_area=0.0, mask=None, max_workers=None
):
    """Make polygon bands for intervals of a continuous surface.

    Args:
        data: Raster, ``(values, transform, crs)`` tuple or point GeoDataFrame.
        column: Numeric value column for point input.
        levels: Finite band boundaries. Outer bands extend to infinity.
        step: Positive band width. Pass either ``levels`` or ``step``.
        base: Reference value for boundaries of the form ``base + k * step``.
        smooth: Gaussian sigma in cells for raster values. Zero skips smoothing.
        min_area: Minimum area of each polygon after clipping, in squared CRS units.
        mask: Polygon GeoDataFrame, GeoSeries or geometry in the data CRS to clip the polygons to.
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        GeoDataFrame with ``lower``, ``upper`` and ``geometry``, one polygon or multipolygon per non-empty band.
        Each band includes its lower value and excludes its upper value.

    Examples:
        >>> raster = ([[0, 1], [0, 1]], (10, 0, 0, 0, -10, 20), "EPSG:32636")
        >>> bands = get_isopolygons(raster, levels=[0.25, 0.75])
    """
    _nonnegative(smooth, "smooth")
    _nonnegative(min_area, "min_area")
    surface = _surface(data, column, smooth)
    finite = surface.values[np.isfinite(surface.values)]
    bounds = _levels(levels, step, base, finite)
    if not finite.size and surface.xy is not None:
        raise ValueError("scattered points need at least three non-collinear locations")
    rows = _band_rows(surface, bounds, finite, max_workers) if finite.size else []
    return _features(rows, ["lower", "upper"], surface, mask, min_area, polygons=True)


def _class_grid(data, column):
    if isinstance(data, gpd.GeoDataFrame):
        data = _read_points(data, column)
        if GRID_ATTR not in data.attrs:
            raise ValueError("class polygons from points require a grid record in attrs")
        codes, keys = pd.factorize(data[column], sort=True)
        points = gpd.GeoDataFrame({"code": codes + 1}, geometry=data.geometry.array, crs=data.crs)
        points.attrs = data.attrs
        raster = _read_raster(rasterize(points, "code"))
        labels = np.nan_to_num(raster.values, nan=0.0).astype(np.intp)
        return _Surface(labels, raster.crs, raster.transform, output_crs=data.crs), keys
    if column is not None:
        raise ValueError("column is only used with a point GeoDataFrame")
    raster = _read_raster(data, categorical=True)
    codes, keys = pd.factorize(raster.values.ravel(), sort=True)
    return _Surface(codes.reshape(raster.values.shape) + 1, raster.crs, raster.transform), keys


def _class_rows(labels, keys):
    for start in range(0, len(keys), MAX_LABEL):
        chunk = (labels > start) & (labels <= start + MAX_LABEL)
        zones = label_zones(np.where(chunk, labels - start, 0).astype(np.uint8), (0.0, 0.0), 1.0)
        for label, geometry in zones.items():
            yield keys[start + label - 1], geometry


def get_class_polygons(data, *, column=None, mask=None, min_area=0.0):
    """Trace the exact cell outlines of raster classes.

    Args:
        data: Raster, ``(values, transform, crs)`` tuple or point GeoDataFrame with grid metadata.
        column: Class column for point input. Missing classes are skipped.
        mask: Polygon GeoDataFrame, GeoSeries or geometry in the data CRS to clip the polygons to.
        min_area: Minimum area of each polygon after clipping, in squared CRS units.

    Returns:
        GeoDataFrame with ``value`` and ``geometry``, one polygon or multipolygon per class.

    Examples:
        >>> raster = ([[1, 2], [1, 2]], (10, 0, 0, 0, -10, 20), "EPSG:32636")
        >>> classes = get_class_polygons(raster)
    """
    _nonnegative(min_area, "min_area")
    surface, keys = _class_grid(data, column)
    return _features(_class_rows(surface.values, keys), ["value"], surface, mask, min_area, polygons=True)


def _horn(values, spacing):
    """Derivative along columns, averaged over adjacent rows with Horn weights."""
    rows, cols = values.shape
    if cols == 1:
        return np.zeros_like(values)
    padded = np.pad(values, 1, mode="edge")
    total = np.zeros_like(values)
    weight = np.zeros_like(values)
    col = np.arange(cols)
    left = col > 0
    right = col < cols - 1
    for i, w in enumerate((1, 2, 1)):
        before = padded[i : i + rows, :cols]
        middle = padded[i : i + rows, 1 : cols + 1]
        after = padded[i : i + rows, 2 : cols + 2]
        has_before = np.isfinite(before) & left
        has_after = np.isfinite(after) & right
        distance = has_before.astype(float) + has_after
        valid = ((distance == 2) | np.isfinite(middle)) & (distance > 0)
        rise = np.where(has_after, after, middle) - np.where(has_before, before, middle)
        total += w * np.divide(rise, distance, out=np.zeros_like(total), where=valid)
        weight += w * valid
    return np.divide(total, weight * spacing, out=np.full_like(total, np.nan), where=weight > 0)


def get_slope_aspect(terrain):
    """Calculate terrain slope and downhill aspect in degrees.

    Args:
        terrain: Elevations in metres as a Raster, ``(values, transform, crs)`` tuple, raster path or polygons
            with a ``height`` column. Geographic rasters are reprojected to the local UTM zone.

    Returns:
        Two rasters on the projected terrain grid. Slope is measured from horizontal. Aspect is clockwise from
        grid north and is NaN on flat ground. Both outputs are NaN where elevation is missing.

    Examples:
        >>> terrain = ([[0, 10], [0, 10]], (10, 0, 0, 0, -10, 20), "EPSG:32636")
        >>> slope, aspect = get_slope_aspect(terrain)
    """
    if isinstance(terrain, gpd.GeoDataFrame):
        terrain = read_layer(terrain, "terrain", kinds=("Polygon",))
        if "height" not in terrain:
            raise ValueError("terrain must have a 'height' column")
        if terrain.empty:
            raise ValueError("terrain must contain polygons with heights")
    raster = _read_raster(read_terrain(terrain))
    if not raster.crs.is_projected:
        crs = gpd.GeoSeries([shapely.box(*raster.bounds)], crs=raster.crs).estimate_utm_crs()
        raster = raster.to_crs(crs)
    values = np.asarray(raster.values, dtype=float)
    x_axis, y_axis = raster.crs.axis_info[:2]
    east = _horn(values, raster.transform[0] * x_axis.unit_conversion_factor)
    north = _horn(values.T, raster.transform[4] * y_axis.unit_conversion_factor).T
    gradient = np.hypot(east, north)
    valid = np.isfinite(values)
    slope = np.where(valid, np.degrees(np.arctan(gradient)), np.nan)
    # reprojected flat ground differs by rounding errors only
    aspect = np.where(valid & (gradient > 1e-10), np.degrees(np.arctan2(-east, -north)) % 360, np.nan)
    aspect[aspect == 360] = 0
    return Raster(slope, raster.transform, raster.crs), Raster(aspect, raster.transform, raster.crs)
