"""Direct-sun hours on the ground among buildings and terrain, computed in ObjectNat's Rust extension."""

import datetime as dt
from typing import Sequence

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

from objectnat import config
from objectnat._rust import insolation_day_stats  # pylint: disable=no-name-in-module
from objectnat.methods.insolation import _points
from objectnat.methods.insolation._sun import day_samples, solar_position
from objectnat.methods.insolation._trees import leaf_state, prepare_trees, validate_tree_parameters
from objectnat.methods.utils.buildings import DEFAULT_HEIGHT, STOREY_HEIGHT, osm_numbers
from objectnat.methods.utils.inputs import check_positive, legacy_arguments, read_area, read_layer
from objectnat.methods.utils.raster import grid_attrs
from objectnat.methods.utils.scene import (
    Scene,
    TerrainInput,
    area_geometry,
    grid_north_azimuth,
    kernel_scene,
    prepare_scene,
    terrain_context,
)
from objectnat.methods.utils.trees import TreeSettings

logger = config.logger

DateInput = dt.date | str


@legacy_arguments(
    renamed={"area": "territory", "grid_step": "cell_size"}, buildings="buildings", terrain=True, trees=True
)
def get_insolation(
    buildings: gpd.GeoDataFrame,
    date: DateInput | tuple[DateInput, DateInput],
    *,
    territory: gpd.GeoDataFrame | gpd.GeoSeries | shapely.Geometry | None = None,
    default_height: float | None = DEFAULT_HEIGHT,
    building_details: bool = False,
    default_roof_angle: float = 30.0,
    terrain: TerrainInput | None = None,
    trees: gpd.GeoDataFrame | None = None,
    tree_settings: TreeSettings | None = None,
    cell_size: float = 2.0,
    time_step_min: float = 10.0,
    day_step: int = 7,
    min_sun_elevation: float = 0.0,
    receiver_height: float = 0.0,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Hours of direct sunlight on the ground during a day or a period, among buildings of known height and
    terrain.

    The sun is followed through every simulated day in ``time_step_min`` steps (NOAA solar position for the
    date and the location of the area, with refraction), so its path changes with latitude and season. For
    every point of a regular grid and every sun position above ``min_sun_elevation`` a ray is cast towards
    the sun; the point is in the sun when the ray passes above every building wall it crosses and above the
    terrain. By default buildings are extruded footprints with flat roofs standing on the terrain. The result shows how
    many hours each place gets and which places stay in shadow all the time.

    Args:
        buildings (gpd.GeoDataFrame):
            Building footprints (Polygon/MultiPolygon) in any CRS. Include the buildings around the area
            of interest too: shadows come from them.
        date (datetime.date | str | tuple):
            One day (``"2026-06-21"``) or a period ``(start, end)``, both days included
            (``("2026-04-22", "2026-08-22")``). Every day is covered from sunrise to sunset.
        territory (gpd.GeoDataFrame | gpd.GeoSeries | shapely geometry | None, optional):
            Where to place receivers. Shapely geometries are taken in the CRS of ``buildings``.
            Defaults to the bounding box of the buildings.
        default_height (float | None, optional):
            Height in metres for buildings with neither height nor building:levels. Defaults to 9.
            None skips those buildings. Heights may be numeric or OSM text. Each level contributes 3 m.
        building_details (bool, optional):
            Read optional OSM S3DB tags: ``building:part``, ``height``, ``min_height``, ``building:levels``,
            ``building:min_level``, ``roof:shape``, ``roof:height``, ``roof:levels``, ``roof:angle``,
            ``roof:direction`` and ``roof:orientation``. Defaults to False. Outlines containing parts are
            replaced by their parts; any uncovered remainder stays a flat volume with the outline's height.
            A part with neither height nor levels inherits the outline height
            or levels, then uses its own configured fallbacks. Bottom and roof tags are not inherited.
            Levels exclude the roof. Receivers below raised volumes are retained.
            Flat, skillion, gabled, hipped, pyramidal and cone roofs, building parts and raised parts with
            flat undersides are exact. Dome, onion, half-dome and round roofs use planar facets;
            half-hipped, side_hipped, quadruple_saltbox and mansard use hipped; gambrel and saltbox use
            gabled; many and unknown shapes use flat. Invalid hipped meshes fall back to gabled;
            holed or non-star-shaped apex roofs fall back to hipped. Balconies, loggias, eaves overhangs,
            dormers, chimneys, parapets and sloped undersides are not modelled.
        default_roof_angle (float, optional):
            Roof slope in degrees when a non-flat roof has no height, levels or angle. Defaults to 30;
            must be finite and in [0, 90). Used only with ``building_details=True``.
        terrain (TerrainInput | None, optional):
            Ground heights in metres. Accepts a :class:`Raster`, a raster file path, a tuple
            ``(values, transform, crs)`` or polygons with a ``height`` column. Without terrain the ground is flat.
        cell_size (float, optional):
            Receiver spacing in metres. Defaults to 2.
        time_step_min (float, optional):
            Time step in minutes; it must divide a day evenly. Defaults to 10.
        day_step (int, optional):
            For a period, simulate every ``day_step``-th day (the last day of the period is always
            included). Defaults to 7.
        min_sun_elevation (float, optional):
            Sun positions lower than this (degrees) count as no sun, e.g. to leave out the low morning and
            evening sun as insolation norms do. Defaults to 0.
        receiver_height (float, optional):
            Height of the receivers above the ground in metres. Defaults to 0.
        max_workers (int | None, optional):
            Number of threads (``None`` uses all cores).
        trees (gpd.GeoDataFrame | None, optional):
            Optional trees in any CRS: Point/MultiPoint (one per point), LineString/MultiLineString
            (centred rows), Polygon/MultiPolygon (clipped hexagonal lattice, including holes; small
            polygons get a representative point). Optional OSM tags ``height`` (else ``est_height``),
            ``diameter_crown``, ``leaf_type`` and ``leaf_cycle`` accept missing values; numeric tags
            accept units, decimal commas and semicolon lists. Needleleaved crowns are cones;
            broadleaved, mixed and unknown types are spheroids. Missing cycles are evergreen for
            needleleaved trees, deciduous otherwise; ``semi_deciduous``/``semi_evergreen`` use the
            deciduous season. Trees stand on terrain; trunks inside building footprints and features
            with non-positive height/diameter are skipped with counted warnings. Defaults to None,
            preserving the original calculation, columns and attributes in both building modes.
        tree_settings (TreeSettings | None, optional):
            Default crown dimensions, light transmittance, leaf season, tree spacing and continuous sunlight
            threshold. None uses the defaults of :class:`TreeSettings`.

    Returns:
        gpd.GeoDataFrame:
            Receiver points in the CRS of ``buildings``; points inside footprints are left out, except
            below raised volumes in details mode. Columns:

            - ``sun_hours``: mean hours of direct sun per day (``0`` for ground that gets no direct sun on any
              simulated day);
            - ``min_sun_hours``: hours on the worst day;
            - ``max_continuous_hours``: the longest uninterrupted sunlit period on the worst day (the least
              of the daily longest periods), for which insolation norms usually set a minimum.

            With ``trees``, ``sun_hours`` and ``min_sun_hours`` are transmittance-weighted;
            ``max_continuous_hours`` uses ``tree_settings.sunlit_threshold``. ``sun_hours_no_trees`` is the mean
            building/terrain-only hours, and ``attrs["trees"]`` is the retained tree count.
            Receivers under crowns are retained. No trunks, branch structure or diffuse light are modelled.

            ``attrs`` contain ``days`` (the simulated dates) and ``day_length_hours`` (mean time the sun is
            above ``min_sun_elevation``) and record the grid, so :func:`rasterize` turns any column into a
            :class:`Raster`.

    Raises:
        ValueError: On missing CRS, a bad time step or period.
        ImportError: If ``terrain`` is a file path and ``rasterio`` is not installed.
    """
    buildings, territory, terrain, trees, settings = _read_scene_inputs(
        buildings, territory, terrain, trees, tree_settings
    )
    check_positive(cell_size=cell_size, time_step_min=time_step_min)
    days = _simulated_days(date, day_step)
    if (territory is None and buildings.empty) or (territory is not None and territory.is_empty):
        return _empty_insolation(buildings.crs, days, trees=trees is not None)
    context = None
    reach = None
    precomputed_sun = None
    if territory is not None:
        context = terrain_context(buildings, territory, terrain)
        clip_area = area_geometry(territory, buildings, buildings.crs, context[0])
        x0, y0, x1, y1 = clip_area.bounds
        if np.all(np.isfinite([x0, y0, x1, y1])):
            precomputed_sun = _sun_positions(
                days, context[0], (x0 + x1) / 2, (y0 + y1) / 2, time_step_min, min_sun_elevation
            )
            if len(precomputed_sun[0]):
                reach = (clip_area, float(precomputed_sun[0][:, 2].min()))
    scene = prepare_scene(
        buildings, territory, terrain, default_height, building_details, default_roof_angle,
        reach=reach, max_workers=max_workers, _context=context,
    )  # fmt: skip
    if trees is not None:
        scene = prepare_trees(scene, trees, buildings, settings)
    blds = scene.blds
    area_geom = clip_area if context is not None else area_geometry(territory, blds, buildings.crs, scene.local_crs)
    x0, y0, x1, y1 = area_geom.bounds
    if not np.all(np.isfinite([x0, y0, x1, y1])):
        return _empty_insolation(buildings.crs, days, trees=trees is not None)
    gx = np.arange(np.floor(x0 / cell_size) * cell_size, x1 + cell_size / 2, cell_size)
    gy = np.arange(np.floor(y0 / cell_size) * cell_size, y1 + cell_size / 2, cell_size)
    receivers, rxy = _points.grid_receivers(scene, area_geom, gx, gy, receiver_height, max_workers)

    suns, offsets = (
        precomputed_sun
        if precomputed_sun is not None
        else _sun_positions(days, scene.local_crs, (x0 + x1) / 2, (y0 + y1) / 2, time_step_min, min_sun_elevation)
    )
    xyz = np.column_stack([rxy, scene.ground_at(rxy) + receiver_height])
    stats = _day_stats(
        scene,
        xyz,
        suns,
        offsets,
        max_workers=max_workers,
        days=days,
        leaf_on=settings.leaf_on,
        sunlit_threshold=settings.sunlit_threshold,
    )
    counts, longest = stats[0], stats[-1]

    step_h = time_step_min / 60.0
    sun_hours = counts.mean(axis=1) * step_h
    attrs = {"days": [d.isoformat() for d in days], "day_length_hours": float(np.mean(np.diff(offsets))) * step_h}
    points = gpd.GeoDataFrame(
        {
            "sun_hours": sun_hours,
            "min_sun_hours": counts.min(axis=1) * step_h,
            "max_continuous_hours": longest.min(axis=1) * step_h,
        },
        geometry=receivers,
        crs=scene.local_crs,
    ).to_crs(buildings.crs)
    if trees is not None:
        points["sun_hours_no_trees"] = stats[1].mean(axis=1) * step_h
        attrs["trees"] = len(scene.trees)
    points.attrs.update(attrs)
    points.attrs.update(grid_attrs(scene.local_crs, cell_size, (gx[0], gy[0])))
    return points


@legacy_arguments(renamed={"area": "territory"}, buildings="buildings", terrain=True, trees=True)
def get_facade_insolation(
    buildings: gpd.GeoDataFrame,
    date: DateInput | tuple[DateInput, DateInput],
    *,
    territory: gpd.GeoDataFrame | gpd.GeoSeries | shapely.Geometry | None = None,
    storey_height: float = STOREY_HEIGHT,
    default_height: float | None = DEFAULT_HEIGHT,
    building_details: bool = False,
    default_roof_angle: float = 30.0,
    terrain: TerrainInput | None = None,
    spacing: float = 3.0,
    window_height: float = 1.2,
    floors: Sequence[int] | None = None,
    time_step_min: float = 10.0,
    day_step: int = 7,
    min_sun_elevation: float = 0.0,
    min_facade_angle: float = 0.0,
    norm_hours: float | None = None,
    max_workers: int | None = None,
    trees: gpd.GeoDataFrame | None = None,
    tree_settings: TreeSettings | None = None,
) -> gpd.GeoDataFrame:
    """
    Hours of direct sunlight on building facades, floor by floor: which windows get sun and which do not.

    Calculation points are placed along every wall of the buildings in ``territory`` (outer walls and courtyard
    walls) every ``spacing`` metres, on every floor at ``window_height`` above the floor level, just in
    front of the wall. Walls shared with a neighbouring building get no points. A point is sunlit when the
    sun is in front of its facade, at least ``min_facade_angle`` away from the facade plane, and the ray
    towards the sun passes above every other wall and the terrain, as in :func:`get_insolation`. All
    buildings cast shadows, including those outside ``territory``.

    Args:
        buildings (gpd.GeoDataFrame):
            Building footprints with heights, as in :func:`get_insolation`.
        date (datetime.date | str | tuple):
            One day or a period ``(start, end)``, as in :func:`get_insolation`.
        territory (gpd.GeoDataFrame | gpd.GeoSeries | shapely geometry | None, optional):
            Buildings intersecting it get facade points (shapely geometries in the CRS of ``buildings``).
            Defaults to all buildings.
        default_height (float | None, optional):
            Height in metres for buildings with neither height nor building:levels. Defaults to 9.
            None skips those buildings. Heights may be numeric or OSM text.
        storey_height (float, optional):
            Height of one storey in metres. Defaults to 3. Buildings without ``height`` are ``building:levels``
            storeys high; those without ``building:levels`` have as many floors as fit in their height.
        building_details (bool, optional):
            Use OSM S3DB volumes, roofs and raised parts, with the tags, exact shapes, approximations and
            unmodelled details documented in :func:`get_insolation`. Defaults to False. Sample boundary
            wall pieces, including gables, only above the volume bottom and below its interpolated top;
            remove points inside another volume at the same height. Floors are measured from the base
            ground, including for raised parts. ``building`` identifies the parent outline and ``part``
            the input volume row (an isolated part is its own parent).
        default_roof_angle (float, optional):
            Fallback roof slope in degrees, as in :func:`get_insolation`. Defaults to 30.
        terrain (TerrainInput | None, optional):
            Ground heights in metres. Accepts a :class:`Raster`, a raster file path, a tuple
            ``(values, transform, crs)`` or polygons with a ``height`` column. Without terrain the ground is flat.
        spacing (float, optional):
            Distance between points along a wall in metres; shorter walls get one point. Defaults to 3.
        window_height (float, optional):
            Height of the points above each floor level in metres. Defaults to 1.2.
        floors (Sequence[int] | None, optional):
            Only these floors (1 is the ground floor). Defaults to all floors.
        time_step_min, day_step, min_sun_elevation:
            Sun sampling, as in :func:`get_insolation`.
        min_facade_angle (float, optional):
            Sun closer than this angle (degrees, horizontal) to the facade plane does not count. Defaults to
            0: any sun in front of the facade counts.
        norm_hours (float | None, optional):
            Required continuous sunlight in hours; adds ``meets_norm`` (``max_continuous_hours >=
            norm_hours``).
        max_workers (int | None, optional):
            Number of threads (``None`` uses all cores).
        trees (gpd.GeoDataFrame | None, optional):
            Optional trees in any CRS: Point/MultiPoint (one per point), LineString/MultiLineString
            (centred rows), Polygon/MultiPolygon (clipped hexagonal lattice, including holes; small
            polygons get a representative point). Optional OSM tags ``height`` (else ``est_height``),
            ``diameter_crown``, ``leaf_type`` and ``leaf_cycle`` accept missing values; numeric tags
            accept units, decimal commas and semicolon lists. Needleleaved crowns are cones;
            broadleaved, mixed and unknown types are spheroids. Missing cycles are evergreen for
            needleleaved trees, deciduous otherwise; ``semi_deciduous``/``semi_evergreen`` use the
            deciduous season. Trees stand on terrain; trunks inside building footprints and features
            with non-positive height/diameter are skipped with counted warnings. Defaults to None,
            preserving the original calculation, columns and attributes in both building modes.
        tree_settings (TreeSettings | None, optional):
            Default crown dimensions, light transmittance, leaf season, tree spacing and continuous sunlight
            threshold. None uses the defaults of :class:`TreeSettings`.

    Returns:
        gpd.GeoDataFrame:
            One point per wall position and floor in the CRS of ``buildings`` with ``building`` (index label
            of the building), ``floor``, ``height`` (above the ground), ``facade_azimuth`` (direction the
            facade faces, degrees clockwise from true north), ``sun_hours``, ``min_sun_hours`` and
            ``max_continuous_hours`` (as in :func:`get_insolation`) and, with ``norm_hours``,
            ``meets_norm``. With ``trees``, hours are weighted by crown transmission, continuous
            periods use ``tree_settings.sunlit_threshold``, ``sun_hours_no_trees`` gives mean building/terrain-only
            hours and ``attrs["trees"]`` gives the retained tree count. Facade placement is unchanged;
            no trunks, branch structure or diffuse light are modelled. ``attrs`` contain ``days`` and ``day_length_hours``.
    """
    buildings, territory, terrain, trees, settings = _read_scene_inputs(
        buildings, territory, terrain, trees, tree_settings
    )
    check_positive(spacing=spacing, storey_height=storey_height, time_step_min=time_step_min)
    days = _simulated_days(date, day_step)
    empty_options = {
        "facade": True,
        "details": building_details,
        "trees": trees is not None,
        "norm": norm_hours is not None,
    }
    if buildings.empty or (territory is not None and territory.is_empty):
        return _empty_insolation(buildings.crs, days, **empty_options)
    context = None
    reach = None
    if territory is not None and min_sun_elevation > 0:
        context = terrain_context(buildings, territory, terrain)
        clip_area = area_geometry(territory, buildings, buildings.crs, context[0])
        reach = (clip_area, float(np.tan(np.radians(min_sun_elevation))))
    scene = prepare_scene(
        buildings, territory, terrain, default_height, building_details, default_roof_angle,
        storey_height=storey_height, reach=reach, max_workers=max_workers, _context=context, _facade_reach=True,
    )  # fmt: skip
    if trees is not None:
        scene = prepare_trees(scene, trees, buildings, settings)
    blds = scene.blds
    pxy, pnormal, powner, floor, height = _facade_receivers(
        scene, territory, buildings.crs, spacing, storey_height, window_height, floors, max_workers=max_workers
    )
    if len(pxy) == 0:
        return _empty_insolation(buildings.crs, days, **empty_options)

    x0, y0 = pxy.min(axis=0)
    x1, y1 = pxy.max(axis=0)
    suns, offsets = _sun_positions(
        days, scene.local_crs, (x0 + x1) / 2, (y0 + y1) / 2, time_step_min, min_sun_elevation
    )
    xyz = np.column_stack([pxy, scene.base[powner] + height])
    stats = _day_stats(
        scene, xyz, suns, offsets, normals=pnormal, min_facing=np.sin(np.radians(min_facade_angle)),
        max_workers=max_workers, days=days, leaf_on=settings.leaf_on, sunlit_threshold=settings.sunlit_threshold,
    )  # fmt: skip
    counts, longest = stats[0], stats[-1]

    step_h = time_step_min / 60.0
    result = gpd.GeoDataFrame(
        {
            "building": blds.index.to_numpy()[powner] if scene.volumes is None else blds["parent"].to_numpy()[powner],
            "floor": floor,
            "height": height,
            "facade_azimuth": _facade_azimuth(scene, pxy, pnormal),
            "sun_hours": counts.mean(axis=1) * step_h,
            "min_sun_hours": counts.min(axis=1) * step_h,
            "max_continuous_hours": longest.min(axis=1) * step_h,
        },
        geometry=shapely.points(pxy),
        crs=scene.local_crs,
    ).to_crs(buildings.crs)
    if scene.volumes is not None:
        result["part"] = blds.index.to_numpy()[powner]
    if trees is not None:
        result["sun_hours_no_trees"] = stats[1].mean(axis=1) * step_h
        result.attrs["trees"] = len(scene.trees)
    if norm_hours is not None:
        result["meets_norm"] = result["max_continuous_hours"] >= float(norm_hours) - 1e-9
    result.attrs.update(
        {"days": [d.isoformat() for d in days], "day_length_hours": float(np.mean(np.diff(offsets))) * step_h}
    )
    return result


def _read_scene_inputs(buildings, territory, terrain, trees, tree_settings):
    buildings = read_layer(buildings, "buildings", kinds=("Polygon",))
    if territory is not None:
        territory = read_area(territory, "territory", shapely_crs=buildings.crs, crs=buildings.crs)
    if isinstance(terrain, gpd.GeoDataFrame):
        terrain = None if terrain.empty else read_layer(terrain, "terrain", kinds=("Polygon",))
        if terrain is not None and terrain.empty:
            terrain = None
    if trees is not None:
        if not (isinstance(trees, (gpd.GeoDataFrame, gpd.GeoSeries)) and trees.empty):
            trees = read_layer(trees, "trees")
        if trees.empty:
            trees = None
    settings = TreeSettings() if tree_settings is None else tree_settings
    validate_tree_parameters(settings)
    return buildings, territory, terrain, trees, settings


def _empty_insolation(crs, days, *, facade=False, details=False, trees=False, norm=False):
    logger.warning("nothing to calculate: check the buildings, their heights, the territory and the spacing")
    columns = {}
    if facade:
        columns.update(building=np.empty(0, dtype=object), floor=np.empty(0, dtype=int), height=[], facade_azimuth=[])
    columns.update(sun_hours=[], min_sun_hours=[], max_continuous_hours=[])
    result = gpd.GeoDataFrame(columns, geometry=[], crs=crs)
    if details:
        result["part"] = np.empty(0, dtype=object)
    if trees:
        result["sun_hours_no_trees"] = []
        result.attrs["trees"] = 0
    if norm:
        result["meets_norm"] = np.empty(0, dtype=bool)
    result.attrs["days"] = [day.isoformat() for day in days]
    return result


def _facade_receivers(scene, territory, crs, spacing, storey_height, window_height, floors, *, max_workers=None):
    """Window points of the buildings in ``territory``: xy, outward normals, row in ``scene.blds``, floor, height."""
    blds = scene.blds
    targets = np.arange(len(blds))
    if territory is not None and len(blds):
        area = area_geometry(territory, blds, crs, scene.local_crs)
        target_geometries = blds.geometry.values if scene.volumes is None else blds["parent_geometry"].to_numpy()
        targets = targets[shapely.intersects(target_geometries, area)]
    if len(targets) == 0:
        nothing = np.empty(0, dtype=int)
        return np.empty((0, 2)), np.empty((0, 2)), nothing, nothing, np.empty(0)
    if scene.volumes is not None:
        return _detailed_facade_points(
            scene, targets, spacing, storey_height, window_height, floors, max_workers=max_workers
        )
    return _simple_facade_points(scene, targets, spacing, storey_height, window_height, floors)


def _facade_azimuth(scene, xy, normals) -> np.ndarray:
    """Direction the facades face, degrees clockwise from true north."""
    centre = (xy.min(axis=0) + xy.max(axis=0)) / 2
    lon, lat = Transformer.from_crs(scene.local_crs, 4326, always_xy=True).transform(*centre)
    north = grid_north_azimuth(scene.local_crs, lon, lat)
    return np.mod(np.degrees(np.arctan2(normals[:, 0], normals[:, 1])) + north, 360)


def _simple_facade_points(scene, targets, spacing, storey_height, window_height, floors):
    """Original flat-roof facade receiver placement."""
    blds = scene.blds
    xy, normals, owner = _facade_points(blds.geometry.values[targets], spacing)
    owner = targets[owner]
    if len(xy):
        on_neighbour, _ = shapely.STRtree(blds.geometry.values).query(shapely.points(xy), predicate="within")
        keep = np.ones(len(xy), dtype=bool)
        keep[on_neighbour] = False
        xy, normals, owner = xy[keep], normals[keep], owner[keep]

    storeys = osm_numbers(blds.get("building:levels", np.full(len(blds), np.nan)))
    storeys = np.where(storeys >= 1, storeys, np.floor(scene.building_height / storey_height))
    floor_counts = np.maximum(storeys[owner], 1).astype(int)
    point_idx = np.repeat(np.arange(len(xy)), floor_counts)
    floor = np.concatenate([np.arange(1, n + 1) for n in floor_counts]) if len(xy) else np.empty(0, dtype=int)
    height = (floor - 1) * storey_height + window_height
    keep = height < scene.building_height[owner[point_idx]]
    if floors is not None:
        keep &= np.isin(floor, list(floors))
    point_idx, floor, height = point_idx[keep], floor[keep], height[keep]
    pxy, pnormal, powner = xy[point_idx], normals[point_idx], owner[point_idx]
    return pxy, pnormal, powner, floor, height


def _detailed_facade_points(scene, targets, spacing, storey_height, window_height, floors, *, max_workers=None):
    """Facade windows on boundary pieces, bounded vertically by each volume and its neighbours."""
    from objectnat.methods.utils._building_details import _facade_boundaries  # pylint: disable=import-outside-toplevel

    walls, normals = _facade_boundaries(scene, targets)
    segments, tops, owner = scene.segments[walls], scene.tops[walls], scene.owner[walls]
    vec = segments[:, 2:] - segments[:, :2]
    count = np.maximum(np.round(np.linalg.norm(vec, axis=1) / spacing).astype(int), 1)
    wall = np.repeat(np.arange(len(walls)), count)
    start = np.repeat(np.cumsum(count) - count, count)
    position = (np.arange(len(wall)) - start + 0.5) / count[wall]
    xy = segments[wall, :2] + position[:, None] * vec[wall] + 0.1 * normals[wall]
    wall_top = tops[wall, 0] + position * (tops[wall, 1] - tops[wall, 0])
    point_owner = owner[wall]
    storeys = osm_numbers(scene.blds.get("building:levels", np.full(len(scene.blds), np.nan)))[point_owner]
    # Where levels are unknown, include windows in a partial top storey if they fit under the gable.
    estimated = np.maximum(np.ceil((scene.building_height[point_owner] - window_height) / storey_height), 0)
    counts = np.where(storeys >= 1, storeys, estimated).astype(int)
    point = np.repeat(np.arange(len(xy)), counts)
    floor = np.arange(len(point)) - np.repeat(np.cumsum(counts) - counts, counts) + 1
    height = (floor - 1) * storey_height + window_height
    powner = point_owner[point]
    z = scene.base[powner] + height
    keep = (height > scene.volumes["B"].to_numpy()[powner]) & (z < wall_top[point])
    if floors is not None:
        keep &= np.isin(floor, list(floors))
    bottom = scene.base + scene.volumes["B"].to_numpy()
    top = scene.base + scene.building_height
    if _points._USE_NATIVE_POINTS:  # pylint: disable=protected-access
        # Classify a wall position once, then check only its associated floor range per neighbour.
        inside, other = _points.within_pairs(scene.blds.geometry.values, xy, max_workers=max_workers)
        pair_counts = counts[inside]
        pair = np.repeat(np.arange(len(inside)), pair_counts)
        local_floor = np.arange(len(pair)) - np.repeat(np.cumsum(pair_counts) - pair_counts, pair_counts)
        receiver = (np.cumsum(counts) - counts)[inside[pair]] + local_floor
        neighbour = other[pair]
        blocked = (neighbour != powner[receiver]) & (bottom[neighbour] <= z[receiver]) & (z[receiver] <= top[neighbour])
        keep[receiver[blocked]] = False
    else:
        inside, other = shapely.STRtree(scene.blds.geometry.values).query(shapely.points(xy[point]), predicate="within")
        blocked = (other != powner[inside]) & (bottom[other] <= z[inside]) & (z[inside] <= top[other])
        keep[inside[blocked]] = False
    return xy[point[keep]], normals[wall[point[keep]]], powner[keep], floor[keep], height[keep]


def _sun_positions(days, local_crs, cx, cy, time_step_min, min_sun_elevation) -> tuple[np.ndarray, list[int]]:
    """Sun directions in grid coordinates ``(t, 3)`` [dx, dy, tan(elevation)] of all days, and day offsets.
    True north differs from grid north away from the projection's central meridian."""
    lon, lat = Transformer.from_crs(local_crs, 4326, always_xy=True).transform(cx, cy)
    grid_north = grid_north_azimuth(local_crs, lon, lat)
    suns, offsets = [], [0]
    for day in days:
        azimuth, elevation = solar_position(day_samples(day, lon, time_step_min), lat, lon)
        up = elevation > max(min_sun_elevation, 0.0)
        angle = np.radians(azimuth[up] - grid_north)
        suns.append(np.column_stack([np.sin(angle), np.cos(angle), np.tan(np.radians(elevation[up]))]))
        offsets.append(offsets[-1] + int(up.sum()))
    return np.concatenate(suns), offsets


def _day_stats(
    scene: Scene,
    xyz,
    suns,
    offsets,
    *,
    normals=None,
    min_facing=0.0,
    max_workers=None,
    days=None,
    leaf_on=("05-01", "10-15"),
    leaves=None,
    sunlit_threshold=0.5,
):
    """Per point and day: sunlit sun positions and the longest sunlit run (Rust kernel, local coordinates)."""
    shift = xyz[:, :2].min(axis=0) if len(xyz) else np.zeros(2)
    segments, tops, kwargs = kernel_scene(scene, shift)
    if normals is not None:
        kwargs.update(normals=np.ascontiguousarray(normals, dtype=float), min_facing=float(min_facing))
    local = xyz.copy()
    local[:, :2] -= shift
    if scene.trees is not None:
        # pylint: disable-next=import-outside-toplevel,no-name-in-module
        from objectnat._rust import insolation_day_stats_trees

        crowns = scene.trees.copy()
        crowns[:, :2] -= shift
        return insolation_day_stats_trees(
            np.ascontiguousarray(local, dtype=float),
            np.ascontiguousarray(suns, dtype=float),
            np.asarray(offsets, dtype=np.int64),
            segments,
            tops,
            crowns,
            leaf_state(days, leaf_on) if leaves is None else leaves,
            sunlit_threshold=float(sunlit_threshold),
            n_threads=max_workers,
            **kwargs,
        )
    return insolation_day_stats(
        np.ascontiguousarray(local, dtype=float),
        np.ascontiguousarray(suns, dtype=float),
        np.asarray(offsets, dtype=np.int64),
        segments,
        tops,
        n_threads=max_workers,
        **kwargs,
    )


def _facade_points(geometries: np.ndarray, spacing: float, offset: float = 0.1):
    """Points along every wall of the polygons, ``offset`` metres in front of it, with the wall's outward
    unit normal and the index of the polygon."""
    parts, part_owner = shapely.get_parts(shapely.orient_polygons(geometries), return_index=True)
    rings, ring_part = [], []
    for k, part in enumerate(parts):
        for ring in [part.exterior, *part.interiors]:
            rings.append(ring)
            ring_part.append(k)
    coords, ring_idx = shapely.get_coordinates(np.array(rings, dtype=object), return_index=True)
    same = ring_idx[1:] == ring_idx[:-1]
    a, b, wall_owner = coords[:-1][same], coords[1:][same], part_owner[np.asarray(ring_part)[ring_idx[:-1][same]]]
    vec = b - a
    length = np.hypot(vec[:, 0], vec[:, 1])
    ok = length > 1e-6
    a, vec, length, wall_owner = a[ok], vec[ok], length[ok], wall_owner[ok]
    normal = np.column_stack([vec[:, 1], -vec[:, 0]]) / length[:, None]  # right of a CCW exterior / CW hole
    count = np.maximum(np.round(length / spacing).astype(int), 1)
    wall = np.repeat(np.arange(len(a)), count)
    position = np.concatenate([(np.arange(n) + 0.5) / n for n in count]) if len(count) else np.empty(0)
    xy = a[wall] + position[:, None] * vec[wall] + offset * normal[wall]
    return xy, normal[wall], wall_owner[wall]


def _simulated_days(date, day_step: int) -> list[dt.date]:
    def as_date(value):
        return dt.date.fromisoformat(value) if isinstance(value, str) else value

    if not isinstance(date, (tuple, list)):
        return [as_date(date)]
    if len(date) != 2:
        raise ValueError("a period must be (start, end)")
    start, end = as_date(date[0]), as_date(date[1])
    if end < start:
        raise ValueError("the period ends before it starts")
    if int(day_step) < 1:
        raise ValueError("day_step must be at least 1")
    days = [start + dt.timedelta(days=k) for k in range(0, (end - start).days + 1, int(day_step))]
    if days[-1] != end:
        days.append(end)
    return days
