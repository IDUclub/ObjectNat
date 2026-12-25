import warnings

import geopandas as gpd
import numpy as np
import shapely
from shapely import Polygon

from objectnat import config
from objectnat.methods.utils.inputs import check_positive, legacy_arguments, read_area, read_layer
from objectnat.methods.utils.raster import grid_attrs
from objectnat.methods.visibility._native import geometries_to_segments, native_visibility_polygons
from objectnat.methods.visibility.isovist import ISOVIST_METRICS, add_isovist_metrics

VIEW_DISC_QUAD_SEGS = 16  # matches Point.buffer(): the view polygon the kernel clips to


def _visibility_accurate_batch(
    points: gpd.GeoSeries, obstacles: gpd.GeoDataFrame, distances: np.ndarray, max_workers: int | None
) -> np.ndarray:
    """
    Visibility polygons for many observers at once (multi-threaded in Rust).

    Observers inside an obstacle get an empty polygon. ``max_workers`` limits the number of threads
    (``None`` uses all cores).
    """
    xy = shapely.get_coordinates(points.values)
    segments, one_sided = geometries_to_segments(obstacles.geometry.values)
    results = native_visibility_polygons(xy, distances, segments, one_sided, n_threads=max_workers)
    inside, _ = obstacles.sindex.query(points.values, predicate="within")
    if len(inside):
        results[np.unique(inside)] = Polygon()
    return results


def read_observers(observers):
    """Single points with their attributes and the geometry column named as in the input."""
    points = read_layer(observers, "observers", kinds=("Point",))
    singles = points.geom_type == "Point"
    if not singles.all():
        config.logger.warning(f"observers: {int((~singles).sum())} rows are left out, not single points")
        points = points[singles]
    if points.empty and not (observers.geometry.isna() | observers.geometry.is_empty).all():
        raise ValueError("observers must contain point geometries")
    name = getattr(observers, "active_geometry_name", "geometry")
    return points if name == "geometry" else points.rename_geometry(name)


def observer_values(observers, name, fallback):
    """Read per-observer values, using the argument where a value is missing."""
    columns = observers.columns.drop(observers.geometry.name)
    column = name
    if name == "view_distance" and "visibility_distance" in columns and name not in columns:
        warnings.warn(
            "The observers column 'visibility_distance' is called 'view_distance' now.",
            FutureWarning,
            stacklevel=3,
        )
        column = "visibility_distance"
    if column not in columns:
        values = np.full(len(observers), fallback, dtype=float)
    else:
        try:
            values = observers[column].to_numpy(dtype=float, na_value=np.nan, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} in observers must contain numbers") from exc
        values[np.isnan(values)] = np.nan if fallback is None else float(fallback)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite for every observer")
    if name == "view_distance" and (values <= 0).any():
        raise ValueError("view_distance must be positive for every observer")
    return values


@legacy_arguments(renamed={"point_from": "observers"})
def get_visibility(
    observers: gpd.GeoDataFrame,
    obstacles: gpd.GeoDataFrame | None = None,
    view_distance: float | None = None,
    *,
    max_workers: int | None = None,
    isovist_metrics: bool = False,
) -> gpd.GeoDataFrame:
    """
    Compute visibility polygons for one or many observer points.

    Each observer gets the exact area visible within its view distance: the view disc minus everything
    hidden behind obstacle walls. Points and obstacles are reprojected to a locally estimated projected
    CRS (typically UTM) for the calculation, and observers are processed in parallel by ObjectNat's Rust
    extension.

    Args:
        observers (gpd.GeoDataFrame):
            GeoDataFrame with point geometries representing observer locations.
            Must have a valid CRS. Any additional attributes are preserved in
            the output.
        obstacles (gpd.GeoDataFrame):
            GeoDataFrame with obstacle geometries (Polygon, MultiPolygon, LineString,
            MultiLineString) in any CRS. If empty or ``None``, no occlusion is
            applied and visibility is limited only by the view distance.
        view_distance (float | None, optional):
            Fallback view distance in metres for points without a value in the
            ``view_distance`` column of ``observers``.
            If ``None`` and the column is also missing, a ``ValueError`` is raised.
        max_workers (int | None, optional):
            Maximum number of threads (``None`` uses all cores).
        isovist_metrics (bool, optional):
            If ``True``, add isovist metric columns to the result, measured in metres in the local CRS:
            ``area``, ``perimeter``, ``compactness`` (4πA/P², 1 for the full disc), ``occlusivity``
            (total length of the occluding edges), ``n_occlusions``, ``min_radial``, ``max_radial``,
            ``mean_radial``, ``std_radial``, ``skew_radial`` (moments of the distance to the boundary over
            all directions, integrated exactly), ``drift`` (distance from the observer to the centroid),
            ``visible_share`` (area / area of the view disc) and ``open_share`` (share of the boundary on the
            view limit). Observers inside an obstacle get NaN.

    Returns:
        gpd.GeoDataFrame:
            GeoDataFrame with the same index and attributes as ``observers``,
            but with the geometry column replaced by visibility polygons. The
            result is returned in the original CRS of ``observers``. Observers
            inside an obstacle get an empty polygon.

    Raises:
        ValueError: If observers have no CRS or contain only non-point geometries, or if a view distance is missing.
    """
    points = read_observers(observers)
    original_crs = points.crs
    local_crs = original_crs if points.empty else points.estimate_utm_crs()
    points_local = points.to_crs(local_crs)
    distances = observer_values(points_local, "view_distance", view_distance)
    obstacles_local = None
    if obstacles is not None and not (isinstance(obstacles, (gpd.GeoDataFrame, gpd.GeoSeries)) and obstacles.empty):
        obstacles_local = read_layer(obstacles, "obstacles", crs=local_crs, kinds=("Polygon", "LineString"))

    if points_local.empty or obstacles_local is None or obstacles_local.empty:
        results = shapely.buffer(points_local.geometry.values, distances, quad_segs=VIEW_DISC_QUAD_SEGS)
    else:
        results = _visibility_accurate_batch(points_local.geometry, obstacles_local, distances, max_workers)

    result_gdf = points_local.copy()
    result_gdf[points_local.geometry.name] = results
    if isovist_metrics:
        add_isovist_metrics(result_gdf, points_local.geometry, distances)
    return result_gdf.to_crs(original_crs)


@legacy_arguments(renamed={"area": "territory"})
def get_isovist_grid(
    obstacles: gpd.GeoDataFrame | None,
    territory: gpd.GeoDataFrame | gpd.GeoSeries | shapely.Geometry,
    *,
    view_distance: float = 200.0,
    cell_size: float = 5.0,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Isovist metrics on a regular grid of observers covering the open ground of an area (an isovist field).

    An observer is placed at the centre of every ``cell_size`` cell of ``territory`` outside the obstacles, and its
    exact visibility polygon within ``view_distance`` is measured as with ``get_visibility(...,
    isovist_metrics=True)``. Obstacles outside the area but within ``view_distance`` of it still block the view.
    :func:`rasterize` turns any metric into a :class:`Raster`, which shows how openness, compactness or
    occlusion change across the area.

    Args:
        obstacles (gpd.GeoDataFrame | None):
            Obstacle geometries (Polygon, MultiPolygon, LineString, MultiLineString) in any CRS; ``None`` or
            empty for open ground.
        territory (gpd.GeoDataFrame | gpd.GeoSeries | shapely.Geometry):
            Area to cover. A shapely geometry is taken in the CRS of ``obstacles``.
        view_distance (float, optional):
            View distance of every observer in metres. Defaults to 200.
        cell_size (float, optional):
            Observer spacing in metres. Time grows with ``(area / cell_size²) * view_distance``. Defaults to 5.
        max_workers (int | None, optional):
            Number of threads (``None`` uses all cores).

    Returns:
        gpd.GeoDataFrame:
            One observer point per open cell, in the CRS of ``territory`` (of ``obstacles`` for a shapely geometry),
            with the isovist metric columns of :func:`get_visibility`: ``area``, ``perimeter``,
            ``compactness``, ``occlusivity``, ``n_occlusions``, ``min_radial``, ``max_radial``,
            ``mean_radial``, ``std_radial``, ``skew_radial``, ``drift``, ``visible_share`` and ``open_share``.
            ``attrs`` record the grid for :func:`rasterize`.

    Raises:
        ValueError: If ``territory`` has no CRS or is empty, or ``view_distance`` or ``cell_size`` is not positive.
    """
    check_positive(cell_size=cell_size, view_distance=view_distance)
    if obstacles is not None and not (isinstance(obstacles, (gpd.GeoDataFrame, gpd.GeoSeries)) and obstacles.empty):
        obstacles = read_layer(obstacles, "obstacles", kinds=("Polygon", "LineString"))
    obstacle_crs = getattr(obstacles, "crs", None)
    area_geom = read_area(territory, "territory", shapely_crs=obstacle_crs)
    crs = obstacle_crs if isinstance(territory, shapely.Geometry) else territory.crs
    if area_geom.is_empty:
        return gpd.GeoDataFrame({name: [] for name in ISOVIST_METRICS}, geometry=[], crs=crs)
    area_series = gpd.GeoSeries([area_geom], crs=crs)
    local_crs = area_series.estimate_utm_crs()
    area_geom = area_series.to_crs(local_crs).iloc[0]

    x0, y0, x1, y1 = area_geom.bounds
    first_x = np.floor(x0 / cell_size) * cell_size + cell_size / 2
    first_y = np.floor(y0 / cell_size) * cell_size + cell_size / 2
    gx = np.arange(first_x, x1, cell_size)
    gy = np.arange(first_y, y1, cell_size)
    xx, yy = np.meshgrid(gx, gy)
    points = shapely.points(xx.ravel(), yy.ravel())
    keep = shapely.covers(area_geom, points)
    scene = None
    if obstacles is not None and not obstacles.empty:
        local_obstacles = obstacles.to_crs(local_crs)
        scene = local_obstacles.iloc[
            local_obstacles.sindex.query(area_geom.buffer(view_distance), predicate="intersects")
        ]
        inside, _ = shapely.STRtree(scene.geometry.values).query(points, predicate="intersects")
        keep[inside] = False
    observers = gpd.GeoDataFrame(geometry=points[keep], crs=local_crs)
    if observers.empty:
        result = gpd.GeoDataFrame({name: [] for name in ISOVIST_METRICS}, geometry=[], crs=area_series.crs)
    else:
        isovists = get_visibility(observers, scene, view_distance, max_workers=max_workers, isovist_metrics=True)
        result = gpd.GeoDataFrame(
            isovists[list(ISOVIST_METRICS)].to_numpy(), columns=list(ISOVIST_METRICS), geometry=observers.geometry
        ).to_crs(area_series.crs)
    result.attrs.update(grid_attrs(local_crs, cell_size, (first_x, first_y)))
    return result
