"""Daylight at windows: how much sky they see and what stands opposite."""

from typing import Sequence

import geopandas as gpd
import numpy as np
import shapely

from objectnat import config
from objectnat.methods.insolation._trees import prepare_trees
from objectnat.methods.insolation.insolation import _day_stats, _facade_azimuth, _facade_receivers, _read_scene_inputs
from objectnat.methods.utils.buildings import DEFAULT_HEIGHT, STOREY_HEIGHT
from objectnat.methods.utils.inputs import check_positive
from objectnat.methods.utils.scene import Scene, TerrainInput, prepare_scene
from objectnat.methods.utils.trees import TreeSettings

logger = config.logger

SECTORS = 72  # of the horizon, 5 degrees each
BANDS = 24  # of elevation, each gives a wall the same light
FULL_SKY = 100 * (np.pi / 4 + 2 / 3) / (7 * np.pi / 6)  # 39.6 %: a wall with nothing in front of it
CHUNK = 50_000  # points in one call of the kernel, limits memory


def get_facade_daylight(
    buildings: gpd.GeoDataFrame,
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
    facing_range: float = 100.0,
    max_workers: int | None = None,
    trees: gpd.GeoDataFrame | None = None,
    tree_settings: TreeSettings | None = None,
    leaves: bool = True,
) -> gpd.GeoDataFrame:
    """
    Daylight at the windows of buildings, floor by floor: the share of sky they see and the distance to the
    building opposite.

    Sunlight depends on the date and on the side a window faces, daylight comes from the whole sky. The function
    gives the vertical sky component: light that reaches a point of a wall directly from an overcast sky, in percent
    of the light on open ground. A wall with nothing in front of it gets 39.6 %. The British guide BRE BR 209 takes
    27 % as enough for good daylight and looks closer at windows where the building opposite rises more than 25
    degrees above them; other countries have their own rules.

    Points are placed along the walls as in :func:`get_facade_insolation`.

    Args:
        buildings (gpd.GeoDataFrame):
            Building footprints with heights, as in :func:`get_insolation`. All of them block the sky.
        territory (gpd.GeoDataFrame | gpd.GeoSeries | shapely geometry | None, optional):
            Buildings intersecting it get points (shapely geometries in the CRS of ``buildings``). Defaults to all
            buildings.
        storey_height, default_height:
            Building heights and floors, as in :func:`get_facade_insolation`.
        building_details, default_roof_angle:
            Building parts and roofs from OpenStreetMap tags, as in :func:`get_facade_insolation`.
        terrain (TerrainInput | None, optional):
            Ground heights, as in :func:`get_insolation`.
        spacing (float, optional):
            Distance between points along a wall in metres; shorter walls get one point. Defaults to 3.
        window_height (float, optional):
            Height of the points above each floor level in metres. Defaults to 1.2.
        floors (Sequence[int] | None, optional):
            Only these floors (1 is the ground floor). Defaults to all floors.
        facing_range (float, optional):
            How far to look for the wall opposite, in metres. Defaults to 100.
        max_workers (int | None, optional):
            Number of threads (``None`` uses all cores).
        trees, tree_settings:
            Trees that dim the sky behind them, as in :func:`get_facade_insolation`. They do not count as something
            opposite.
        leaves (bool, optional):
            Whether deciduous trees have leaves. Defaults to True. ``tree_settings.leaf_on`` has no effect here.

    Returns:
        gpd.GeoDataFrame:
            One point per wall position and floor in the CRS of ``buildings`` with ``building`` (index label of the
            building), ``floor``, ``height`` (above the ground), ``facade_azimuth`` (direction the wall faces, degrees
            clockwise from true north) and

            - ``sky_component``: the vertical sky component, percent, from 0 to 39.6;
            - ``facing_distance``: distance straight ahead to the first wall that rises above the window, metres;
              NaN when there is none within ``facing_range``;
            - ``obstruction_angle``: angle above the horizontal of the highest wall straight ahead within
              ``facing_range``, degrees; 0 when there is none.

            With ``trees``, ``sky_component_no_trees`` is added; with ``building_details``, ``part``.

    Notes:
        - The sky is that of the CIE standard overcast day, three times brighter overhead than at the horizon. It is
          sampled in 72 directions and 24 elevations.
        - Light reflected from walls and ground, balconies and the size of windows and rooms are not modelled.

    Examples:
        >>> from objectnat import get_building_heights, get_facade_daylight, load_example
        >>> buildings = get_building_heights(load_example("buildings"), storeys_column="storeys_count")
        >>> block = buildings.geometry.iloc[0].buffer(100)
        >>> windows = get_facade_daylight(buildings, territory=block, floors=[1])
        >>> dark = windows[windows["sky_component"] < 27]
    """
    buildings, territory, terrain, trees, settings = _read_scene_inputs(
        buildings, territory, terrain, trees, tree_settings
    )
    check_positive(spacing=spacing, storey_height=storey_height, facing_range=facing_range)
    if buildings.empty or (territory is not None and territory.is_empty):
        return _empty_daylight(buildings.crs, building_details, trees is not None)
    scene = prepare_scene(
        buildings, territory, terrain, default_height, building_details, default_roof_angle,
        storey_height=storey_height, max_workers=max_workers,
    )  # fmt: skip
    if trees is not None:
        scene = prepare_trees(scene, trees, buildings, settings)
    xy, normals, owner, floor, height = _facade_receivers(
        scene, territory, buildings.crs, spacing, storey_height, window_height, floors, max_workers=max_workers
    )
    if len(xy) == 0:
        return _empty_daylight(buildings.crs, building_details, trees is not None)
    xyz = np.column_stack([xy, scene.base[owner] + height])
    sky = _sky_component(scene, xyz, normals, leaves, max_workers)
    distance, angle = _straight_ahead(scene, xyz, normals, facing_range)

    blds = scene.blds
    result = gpd.GeoDataFrame(
        {
            "building": (blds.index if scene.volumes is None else blds["parent"]).to_numpy()[owner],
            "floor": floor,
            "height": height,
            "facade_azimuth": _facade_azimuth(scene, xy, normals),
            "sky_component": sky[0],
            "facing_distance": distance,
            "obstruction_angle": angle,
        },
        geometry=shapely.points(xy),
        crs=scene.local_crs,
    ).to_crs(buildings.crs)
    if scene.volumes is not None:
        result["part"] = blds.index.to_numpy()[owner]
    if trees is not None:
        result["sky_component_no_trees"] = sky[1]
        result.attrs["trees"] = len(scene.trees)
    return result


def _empty_daylight(crs, details, trees) -> gpd.GeoDataFrame:
    logger.warning("nothing to calculate: check the buildings, their heights, the territory and the spacing")
    columns = {"building": np.empty(0, dtype=object), "floor": np.empty(0, dtype=int)}
    names = ["height", "facade_azimuth", "sky_component", "facing_distance", "obstruction_angle"]
    columns.update({name: np.empty(0) for name in names})
    result = gpd.GeoDataFrame(columns, geometry=[], crs=crs)
    if details:
        result["part"] = np.empty(0, dtype=object)
    if trees:
        result["sky_component_no_trees"] = np.empty(0)
        result.attrs["trees"] = 0
    return result


def _band_elevations() -> np.ndarray:
    """Middle elevations of bands of the overcast sky that light a vertical wall equally."""
    h = np.linspace(0, np.pi / 2, 20_001)
    light = h / 2 + np.sin(2 * h) / 4 + 2 / 3 * (1 - np.cos(h) ** 3)  # integral of cos(h)^2 (1 + 2 sin(h))
    return np.interp((np.arange(BANDS) + 0.5) / BANDS * light[-1], light, h)


def _sky_component(scene: Scene, xyz, normals, leaves, max_workers) -> list[np.ndarray]:
    """Vertical sky component of every point, percent; with trees also without them."""
    # The kernel counts clear directions per "day"; here a day is a sector of the horizon with all its elevations.
    azimuth = np.radians((np.arange(SECTORS) + 0.5) * 360 / SECTORS)
    towards = np.column_stack([np.sin(azimuth), np.cos(azimuth)])
    rays = np.column_stack([np.repeat(towards, BANDS, axis=0), np.tile(np.tan(_band_elevations()), SECTORS)])
    offsets = np.arange(SECTORS + 1) * BANDS
    states = np.full(SECTORS, int(leaves), dtype=np.uint8)
    parts = []
    for first in range(0, len(xyz), CHUNK):
        part = slice(first, first + CHUNK)
        counts = _day_stats(
            scene, xyz[part], rays, offsets, normals=normals[part], leaves=states, max_workers=max_workers
        )[:-1]
        facing = np.maximum(normals[part] @ towards.T, 0)
        parts.append([FULL_SKY / BANDS * (count * facing).sum(axis=1) / facing.sum(axis=1) for count in counts])
    return [np.concatenate(values) for values in zip(*parts)]


def _straight_ahead(scene: Scene, xyz, normals, reach) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the first wall straight ahead that rises above each point, and the angle to the highest one."""
    distance, slope = np.full(len(xyz), np.inf), np.zeros(len(xyz))
    walls = scene.segments
    tree = shapely.STRtree(shapely.linestrings(walls.reshape(-1, 2, 2)))
    # floors of one wall position share the ray
    spots, spot = np.unique(np.column_stack([xyz[:, :2], normals]), axis=0, return_inverse=True)
    order = np.argsort(spot.ravel(), kind="stable")
    first = np.searchsorted(spot.ravel()[order], np.arange(len(spots) + 1))
    for start in range(0, len(spots), CHUNK):
        origin, ahead = spots[start : start + CHUNK, :2], spots[start : start + CHUNK, 2:]
        ray, wall = tree.query(shapely.linestrings(np.stack([origin, origin + reach * ahead], axis=1)), "intersects")
        a, along = walls[wall, :2], walls[wall, 2:] - walls[wall, :2]
        across = ahead[ray, 0] * along[:, 1] - ahead[ray, 1] * along[:, 0]
        ok = np.abs(across) > 1e-9  # walls along the ray are met at their neighbours' ends
        ray, wall, a, along, across = ray[ok], wall[ok], a[ok], along[ok], across[ok]
        gap = a - origin[ray]
        far = np.maximum((gap[:, 0] * along[:, 1] - gap[:, 1] * along[:, 0]) / across, 1e-6)
        top = scene.tops[wall]
        if top.ndim == 2:
            position = np.clip((gap[:, 0] * ahead[ray, 1] - gap[:, 1] * ahead[ray, 0]) / across, 0, 1)
            top = top[:, 0] + position * (top[:, 1] - top[:, 0])
        # every hit concerns all floors at this position
        floors = np.diff(first)[start + ray]
        hit = np.repeat(np.arange(len(ray)), floors)
        level = np.arange(len(hit)) - np.repeat(np.cumsum(floors) - floors, floors)
        point = order[first[start + ray[hit]] + level]
        rise = top[hit] - xyz[point, 2]
        above = rise > 0
        np.minimum.at(distance, point[above], far[hit[above]])
        np.maximum.at(slope, point[above], rise[above] / far[hit[above]])
    return np.where(np.isfinite(distance), distance, np.nan), np.degrees(np.arctan(slope))
