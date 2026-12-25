"""Environment of a city at street level: greenery in view against traffic noise, and homes where it is poor."""

from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from scipy.signal import fftconvolve
from shapely.geometry.base import BaseGeometry
from tqdm.auto import tqdm

from objectnat import config
from objectnat._rust import viewshed_count_grid  # pylint: disable=no-name-in-module
from objectnat.methods.ecology._grid import Grid, cover, open_water, outline, sample, single_trees
from objectnat.methods.ecology.network import _homes, _Layers, _local_territory, _mixed_layer, _tag
from objectnat.methods.noise import simulate_noise_grid
from objectnat.methods.noise.road_noise import ROAD_NOISE_DB
from objectnat.methods.utils.buildings import DEFAULT_STOREYS, STOREY_HEIGHT, building_storeys
from objectnat.methods.utils.inputs import check_positive, read_layer
from objectnat.methods.utils.raster import Raster
from objectnat.methods.utils.scene import prepare_scene
from objectnat.methods.visibility.viewshed import _target_grid, get_viewshed_catchment

FINE = 5  # metres: cell on which views are counted
CELL = 10  # metres: cell of the greenery, of the noise and of the result
TILE = 5_000
MARGIN = 200  # metres around a tile whose greenery is seen from it
NOISE_REACH = 300  # metres: roads farther than this do not matter next to the tile's own ones
EYE = 1.6
# crown height, metres, and weight per hectare of greenery
KINDS = {"tree": (6.0, 1.0), "park": (1.0, 0.5), "lawn": (0.5, 0.3)}
SINGLE_TREE = (6.0, 0.004)  # crown height and crown area, hectares
RADII = (25, 50, 75, 100, 125, 150)
NEAR = 25  # metres within which greenery counts in full; farther its weight falls with the square of the distance
ENOUGH = 0.05  # weighted hectares in view that make a quiet place neutral: about a dozen crowns nearby
QUIET_DB, LOUD_DB, FLOOR_DB = 55, 75, 50  # noise load 0 and 1; the lowest level simulated
NOISE_WEIGHT = 0.55
BORROW = 8  # cells around a tile from which cells inside buildings borrow the noise level
AROUND = 35  # metres around a home in which its surroundings are judged
LOUD = 0.5  # noise load of the loudest side from which a home is loud: 65 dB


class EnvironmentField(NamedTuple):
    """
    Result of :func:`get_environment_field`: rasters of 10 m cells, ``NaN`` where nothing was computed.

    Attributes:
        score: From -1 (no greenery in view, loud) through 0 (neutral) to 1 (green and quiet); ``NaN`` on the sea and
            on lakes that only the land cover shows.
        green_view: Greenery in view at eye height, hectares weighted by kind and distance.
        noise: Load of traffic noise from 0 (55 dB and less) to 1 (75 dB and more).
        open_share: Share of the cell outside buildings.
    """

    score: Raster
    green_view: Raster
    noise: Raster
    open_share: Raster


def get_environment_field(
    territory: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry,
    greenery: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
    *,
    land_cover: Raster | None = None,
    water: gpd.GeoDataFrame | None = None,
    railways: gpd.GeoDataFrame | None = None,
    trees: gpd.GeoDataFrame | None = None,
    min_buildings: int = 50,
    default_storeys: float = DEFAULT_STOREYS,
    max_workers: int | None = None,
) -> EnvironmentField:
    """
    Compute how green and how quiet every place of a city is at street level.

    Greenery in view is counted over buildings of known height within 150 m, nearer greenery weighing more; traffic
    noise comes from streets and tram lines with diffraction around buildings. A place is good when much greenery is
    seen, and noise pulls it down the more, the less greenery there is. Large territories are computed in tiles of
    5 km, so memory does not grow with them.

    Layers may be in any CRS and carry OpenStreetMap tags as columns, as for :func:`get_ecological_network`. They
    should reach 500 m beyond the territory.

    Args:
        territory:
            Polygons of the territory as a GeoDataFrame, GeoSeries or geometry in the CRS of greenery.
        greenery (gpd.GeoDataFrame):
            Green polygons.
        buildings (gpd.GeoDataFrame):
            Building polygons; ``building:levels`` or ``height`` gives their number of storeys.
        streets (gpd.GeoDataFrame):
            Street lines; ``highway`` gives their noise.
        land_cover (Raster | None, optional):
            Land cover with the class codes of ESA WorldCover, in any CRS: trees and lawns that are not mapped.
        water (gpd.GeoDataFrame | None, optional):
            Water polygons, cut out of the greenery.
        railways (gpd.GeoDataFrame | None, optional):
            Railway lines; those with ``railway=tram`` make noise.
        trees (gpd.GeoDataFrame | None, optional):
            Single trees as points and tree rows as lines.
        min_buildings (int, optional):
            Fewest buildings in a full tile; sparser tiles are left empty, a smaller tile needs its share of them.
        default_storeys: Storeys for buildings without ``building:levels`` or ``height``.
        max_workers (int | None, optional):
            Number of threads; ``None`` uses all.

    Returns:
        (EnvironmentField): Rasters in the local UTM CRS.

    Raises:
        ValueError: If ``territory`` is empty.
    """
    check_positive(default_storeys=default_storeys)
    if max_workers is not None:
        check_positive(max_workers=max_workers)
    greenery = _mixed_layer(greenery, "greenery", ("Polygon",))
    crs, area = _local_territory(territory, greenery.crs)
    layers = _Layers(crs, area.buffer(2 * MARGIN + NOISE_REACH))
    streets = layers.lines(streets, "streets")
    streets = streets[_tag(streets, "tunnel").isin(["", "no"]) & _tag(streets, "location").ne("underground")]
    level = _tag(streets, "highway").str.removesuffix("_link").map(ROAD_NOISE_DB)
    railways = layers.lines(railways, "railways")
    tram = railways[_tag(railways, "railway").eq("tram")]
    roads = pd.concat([streets.geometry[level.notna()], tram.geometry], ignore_index=True)
    level = np.r_[level.dropna().to_numpy(float), np.full(len(tram), float(ROAD_NOISE_DB["tram"]))]
    buildings = layers.polygons(buildings, "buildings")
    buildings = buildings[_tag(buildings, "building").ne("no")]
    heights = building_storeys(buildings, default_storeys).clip(1, 40) * STOREY_HEIGHT
    data = {
        "greenery": layers.near(greenery)[["geometry"]],
        "water": layers.polygons(water, "water")[["geometry"]],
        "buildings": buildings[["geometry"]].assign(height=heights),
        "roads": gpd.GeoDataFrame({"source_noise_db": level}, geometry=roads.array, crs=crs),
        "trees": single_trees(_mixed_layer(trees, "trees", ("Point", "LineString"), crs=crs), crs),
    }
    low = np.floor(np.array(area.bounds[:2]) / CELL).astype(int)
    high = np.ceil(np.array(area.bounds[2:]) / CELL).astype(int)
    nx, ny = high - low
    whole = np.full((4, ny, nx), np.nan, dtype=np.float32)
    shapely.prepare(area)
    tiles = [box for box in _tiles(low, high) if area.intersects(box)]
    for box in tqdm(tiles, desc="Environment field", disable=not config.enable_tqdm_bar):
        if len(_near(data["buildings"], box)) < max(min_buildings * box.area / TILE**2, 1):
            continue
        i0, j0, i1, j1 = (np.array(box.bounds) // CELL).astype(int) - np.tile(low, 2)
        whole[:, j0:j1, i0:i1] = _tile(data, land_cover, box, crs, max_workers)
    if land_cover is not None:
        grid = Grid(float(low[0] * CELL), float(low[1] * CELL), CELL, int(nx), int(ny), max_workers)
        whole[0, open_water(land_cover, cover(data["water"].geometry.array, grid), grid, crs)] = np.nan
    transform = (float(CELL), 0.0, float(low[0] * CELL), 0.0, -float(CELL), float(high[1] * CELL))
    return EnvironmentField(*(Raster(values[::-1], transform, crs) for values in whole))


def get_housing_environment(
    field: EnvironmentField,
    buildings: gpd.GeoDataFrame,
    *,
    floor_area_column: str | None = None,
    default_storeys: float = DEFAULT_STOREYS,
) -> gpd.GeoDataFrame:
    """
    Judge the surroundings of every home by the environment field and tell why they are poor.

    Args:
        field (EnvironmentField):
            Result of :func:`get_environment_field`.
        buildings (gpd.GeoDataFrame):
            Building polygons; ``building`` and ``building:levels`` tell homes and their floor area.
        floor_area_column (str | None, optional):
            Column of ``buildings`` with the floor area of homes, m2, instead of the tags.
        default_storeys (float, optional):
            Storeys of homes without ``building:levels`` or ``height``.

    Returns:
        (gpd.GeoDataFrame): Points of homes in the CRS of ``buildings``: ``floor_area``, ``score`` within 35 m,
            ``noise`` on the loudest side and ``cause``: ``green`` (little greenery in view), ``noise``, ``both`` or
            an empty string where the surroundings are not poor.
    """
    crs, (_, _, west, _, _, north) = field.score.crs, field.score.transform
    check_positive(default_storeys=default_storeys)
    buildings = _mixed_layer(buildings, "buildings", ("Polygon",))
    local = _Layers(crs, shapely.box(*field.score.bounds)).near(buildings)
    xy, floor = _homes(local, shapely.box(*field.score.bounds), floor_area_column, default_storeys)
    share = np.where(np.isfinite(field.score.values), field.open_share.values, 0.0)  # the sea is no surroundings
    size = int(2 * AROUND / CELL) // 2 * 2 + 1
    ground = ndimage.uniform_filter(share, size)
    known = ndimage.minimum_filter(np.isfinite(field.open_share.values), 3) & (ground > 0.02)
    col, row = ((xy[:, 0] - west) // CELL).astype(int), ((north - xy[:, 1]) // CELL).astype(int)
    ok = (row >= 0) & (row < share.shape[0]) & (col >= 0) & (col < share.shape[1])
    ok[ok] = known[row[ok], col[ok]]
    row, col = row[ok], col[ok]

    def mean(values):
        return (ndimage.uniform_filter(np.nan_to_num(values) * share, size) / np.maximum(ground, 1e-3))[row, col]

    score, quiet = mean(field.score.values), mean(_balance(field.green_view.values, 0))
    # Noise differs between the street and the yard: a home is judged by its loudest side.
    noise = ndimage.maximum_filter(np.where(share > 0.2, np.nan_to_num(field.noise.values), 0), size)[row, col]
    bare, loud = quiet < 0, noise >= LOUD
    cause = np.select([score >= 0, bare & loud, bare], ["", "both", "green"], "noise")
    homes = {"floor_area": floor[ok], "score": score, "noise": noise, "cause": cause}
    return gpd.GeoDataFrame(homes, geometry=shapely.points(xy[ok]), crs=crs).to_crs(buildings.crs)


def get_problem_areas(
    homes: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame | None = None,
    *,
    cell_size: float = 500,
    min_floor_area: float = 3_000,
) -> gpd.GeoDataFrame:
    """
    Sum up homes with poor surroundings by hexagons or by given zones, such as districts or towns.

    The environment field itself must not be averaged over a district: parks hide the poor blocks between them. What
    is passed up is the share of housing that stands in poor surroundings.

    Args:
        homes (gpd.GeoDataFrame):
            Result of :func:`get_housing_environment`.
        zones (gpd.GeoDataFrame | None, optional):
            Polygons to sum by; ``None`` makes hexagons.
        cell_size (float, optional):
            Side in metres of a square of the same area as a hexagon.
        min_floor_area (float, optional):
            Zones with less floor area of homes, m2, are left out.

    Returns:
        (gpd.GeoDataFrame): Zones with ``floor_area``, ``poor_area``, ``poor_share``, the parts of the poor area by
            cause (``green_area``, ``noise_area``, ``both_area``) and the main ``cause``, the worst first.
    """
    homes = read_layer(homes, "homes", kinds=("Point",))
    homes = homes[homes.geom_type == "Point"]
    for name in ("cause", "floor_area"):
        if name not in homes:
            raise ValueError(f"homes must have a {name!r} column")
    if isinstance(zones, (gpd.GeoDataFrame, gpd.GeoSeries)) and zones.empty:
        zones = None
    if zones is not None:
        zones = read_layer(zones, "zones", kinds=("Polygon",))
        if zones.empty:
            zones = None
    check_positive(cell_size=cell_size)
    crs = homes.crs if zones is None else zones.crs
    local = homes.to_crs(homes.estimate_utm_crs()) if len(homes) else homes
    if zones is None:
        zone, shapes = _hexagons(shapely.get_coordinates(local.geometry.array), cell_size)
        home, zones = np.arange(len(local)), gpd.GeoDataFrame(geometry=shapes, crs=local.crs)
    else:
        zones = zones.reset_index(drop=True)
        home, zone = zones.to_crs(local.crs).sindex.query(local.geometry.array, predicate="intersects")
    cause, floor = local["cause"].to_numpy()[home], local["floor_area"].to_numpy()[home]
    total = {"floor_area": np.ones(len(home), dtype=bool), "poor_area": cause != ""}
    total |= {f"{name}_area": cause == name for name in ("green", "noise", "both")}
    table = {name: np.bincount(zone[mask], floor[mask], minlength=len(zones)) for name, mask in total.items()}
    zones = zones.assign(**table)
    zones["poor_share"] = zones.poor_area / zones.floor_area.where(zones.floor_area > 0)
    noisy = np.where(zones.both_area + zones.noise_area >= zones.poor_area / 3, "both", "green")
    zones["cause"] = np.select([zones.poor_area <= 0, zones.noise_area > zones.poor_area / 2], ["", "noise"], noisy)
    zones = zones[zones.floor_area >= max(min_floor_area, 1e-9)].sort_values("poor_area", ascending=False)
    return zones.reset_index(drop=True).to_crs(crs)


def _tiles(low, high) -> list:
    """Squares of ``TILE`` metres cut by the rectangle ``low``-``high`` of cells."""
    n = TILE // CELL
    cuts = [np.unique(np.r_[a, np.arange(a // n + 1, -(-b // n)) * n, b]) * CELL for a, b in zip(low, high)]
    columns, rows = (list(zip(cut[:-1], cut[1:])) for cut in cuts)
    return [shapely.box(x0, y0, x1, y1) for y0, y1 in rows for x0, x1 in columns]


def _near(gdf, box):
    return gdf.iloc[np.sort(gdf.sindex.query(box, predicate="intersects"))]


def _balance(seen, noise):
    nature = 1 - np.exp2(-seen / ENOUGH)
    return np.clip(2 * nature - 1 - noise * (1 - nature), -1, 1)


def _tile(data, land_cover, box, crs, max_workers) -> np.ndarray:
    """Score, greenery in view, noise load and open share on the cells of a tile, south row first."""
    x0, y0, x1, y1 = box.bounds
    grid = Grid(x0, y0, FINE, int(x1 - x0) // FINE, int(y1 - y0) // FINE)
    around = box.buffer(MARGIN, join_style="mitre")
    near = _near(data["buildings"], around.buffer(MARGIN, join_style="mitre"))
    points, deep = _green_points(data, land_cover, around, crs)
    seen = _seen_through(points, near, grid, max_workers) + _seen_deep(deep, around, grid)
    noise = _noise_load(data, land_cover, box, crs, max_workers)
    k = CELL // FINE

    def mean(values):
        return values.reshape(grid.ny // k, k, grid.nx // k, k).mean(axis=(1, 3))

    is_open = ~cover(near.geometry.array, grid)
    share = mean(is_open.astype(float))
    # Means over the open ground of a cell; a cell under a building keeps what is borrowed from beside it.
    found = [
        np.where(share > 0, mean(values * is_open) / np.maximum(share, 1e-6), mean(values))
        for values in (_balance(seen, NOISE_WEIGHT * noise), seen, noise)
    ]
    return np.stack([*found, share])


def _green_points(data, land_cover, area, crs) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Greenery as points to look from, and the weights of the cells deep inside large woods."""
    x0, y0, x1, y1 = area.bounds
    grid = Grid(x0, y0, CELL, int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL)))
    kind = np.zeros((grid.ny, grid.nx), dtype=int)  # 0 none, 1 tree, 2 park, 3 lawn
    if land_cover is not None:
        kind[sample(land_cover, (30, 40, 90), grid, crs)] = 3
    green = cover(_near(data["greenery"], area).geometry.array, grid)
    kind[green & ~cover(_near(data["water"], area).geometry.array, grid)] = 2
    if land_cover is not None:
        kind[sample(land_cover, (10,), grid, crs)] = 1
    # Lines of sight from deep inside large woods take most of the time and meet almost no obstacles there.
    depth = ndimage.distance_transform_edt(np.pad(kind > 0, 1, mode="edge"))[1:-1, 1:-1] * CELL
    deep = (kind > 0) & (depth > max(RADII) + CELL)
    height, weight = np.array([(0.0, 0.0), *KINDS.values()]).T
    weight = weight * CELL * CELL / 1e4
    j, i = np.nonzero((kind > 0) & ~deep)
    xy = np.column_stack([x0 + (i + 0.5) * CELL, y0 + (j + 0.5) * CELL])
    single = shapely.get_coordinates(_near(data["trees"], area).geometry.array)
    # Mapped trees are added where the satellite saw none.
    column, row = ((single - (x0, y0)) // CELL).astype(int).T
    ok = (column >= 0) & (column < grid.nx) & (row >= 0) & (row < grid.ny)
    ok[ok] = kind[row[ok], column[ok]] != 1
    single = single[ok]
    return (
        gpd.GeoDataFrame(
            {
                "observer_height": np.r_[height[kind[j, i]], np.full(len(single), SINGLE_TREE[0])],
                "w": np.r_[weight[kind[j, i]], np.full(len(single), SINGLE_TREE[1])],
            },
            geometry=shapely.points(np.concatenate([xy, single])),
            crs=crs,
        ),
        np.where(deep, weight[kind], 0.0),
    )


def _ring_weights() -> np.ndarray:
    """Weight of each nested view distance; their sums fall as the size of a crown in view, by the distance squared."""
    middle = (np.r_[0, RADII[:-1]] + np.array(RADII)) / 2
    k = np.minimum(1, (NEAR / middle) ** 2)
    return np.r_[k[:-1] - k[1:], k[-1]]


def _seen_deep(weight, area, grid) -> np.ndarray:
    """What is seen of the cells deep inside woods, without obstacles."""
    if not weight.any():
        return np.zeros((grid.ny, grid.nx))
    n = max(RADII) // CELL
    y, x = np.mgrid[-n : n + 1, -n : n + 1] * CELL
    kernel = sum(ring * (np.hypot(x, y) <= radius) for radius, ring in zip(RADII, _ring_weights()))
    found = np.clip(fftconvolve(weight, kernel, mode="same"), 0, None)
    row = (grid.y0 + (np.arange(grid.ny) + 0.5) * grid.cell - area.bounds[1]) / CELL - 0.5
    col = (grid.x0 + (np.arange(grid.nx) + 0.5) * grid.cell - area.bounds[0]) / CELL - 0.5
    return ndimage.map_coordinates(found, np.meshgrid(row, col, indexing="ij"), order=1, mode="nearest")


def _seen_through(points, buildings, grid, max_workers) -> np.ndarray:
    """Weighted hectares of greenery seen from every cell: lines of sight are symmetric, so they run from it."""
    values = np.zeros((grid.ny, grid.nx))
    if points.empty:
        return values
    points = pd.concat(
        [points.assign(w=points.w * w, view_distance=float(r)) for r, w in zip(RADII, _ring_weights())],
        ignore_index=True,
    )
    scene = prepare_scene(buildings, points, None, None)
    local = points.to_crs(scene.local_crs)
    radius = local["view_distance"].to_numpy(float)
    eye = local["observer_height"].to_numpy(float)

    def add(i, j, sums):
        a, b = np.maximum((i, j), 0)
        c, d = min(i + sums.shape[1], grid.nx), min(j + sums.shape[0], grid.ny)
        if c > a and d > b:
            values[b:d, a:c] += sums[b - j : d - j, a - i : c - i]

    if not scene.local_crs.equals(points.crs):  # a tile at the edge of a UTM zone
        seen = get_viewshed_catchment(
            points, buildings, target_height=EYE, cell_size=grid.cell,
            weight_column="w", max_workers=max_workers,
        )  # fmt: skip
        i, j = ((shapely.get_coordinates(seen.geometry.array) - (grid.x0, grid.y0)) // grid.cell).astype(int).T
        ok = (i >= 0) & (i < grid.nx) & (j >= 0) & (j < grid.ny)
        np.add.at(values, (j[ok], i[ok]), seen["weight"].to_numpy()[ok])
        return values
    xy = shapely.get_coordinates(local.geometry.array)
    usable = np.ones(len(xy), dtype=bool)
    if len(scene.blds):
        inside, _ = shapely.STRtree(scene.blds.geometry.array).query(shapely.points(xy), predicate="within")
        usable[inside] = False
    if not usable.any():
        return values
    xy, radius, weight = xy[usable], radius[usable], local["w"].to_numpy(float)[usable]
    eyes = np.column_stack([xy, scene.ground_at(xy) + eye[usable]])
    target, target_z, shift, (segments, tops, kwargs) = _target_grid(
        scene, xy, radius, grid.cell, EYE, False, limit=True
    )
    x0, y0, cell, nx, ny = target
    eyes[:, :2] -= shift
    _, sums = viewshed_count_grid(
        np.ascontiguousarray(eyes, dtype=float), np.ascontiguousarray(radius, dtype=float),
        (x0 - shift[0], y0 - shift[1], cell, nx, ny), target_z, segments, tops,
        weights=np.ascontiguousarray(weight), n_threads=max_workers, **kwargs,
    )  # fmt: skip
    add(int(round((x0 - grid.x0) / cell)), int(round((y0 - grid.y0) / cell)), sums)
    return values


def _noise_load(data, land_cover, box, crs, max_workers) -> np.ndarray:
    """Load of traffic noise from 0 to 1 on the fine cells of a tile."""
    area = box.buffer(NOISE_REACH, join_style="mitre")
    # Receivers stand at multiples of the cell: the corners of the cells of the tile. The rows around them let a
    # building on the border of two tiles borrow the same level in both.
    x0, y0, x1, y1 = box.buffer(BORROW * CELL, join_style="mitre").bounds
    nx, ny = int(x1 - x0) // CELL + 1, int(y1 - y0) // CELL + 1
    level = np.full((ny, nx), float(FLOOR_DB))
    roads = _near(data["roads"], area).clip(area)
    roads = roads[roads.geom_type.isin(["LineString", "MultiLineString"])]
    buildings = _near(data["buildings"], area)
    if len(roads):
        crowns = list(shapely.buffer(_near(data["trees"], area).geometry.array, 3, quad_segs=4))
        if land_cover is not None:
            size = [int(np.ceil((b - a) / CELL)) for a, b in zip(area.bounds[:2], area.bounds[2:])]
            grid = Grid(area.bounds[0], area.bounds[1], CELL, *size)
            crowns += list(shapely.get_parts(outline(sample(land_cover, (10,), grid, crs), grid)))
        heard = simulate_noise_grid(
            roads,
            buildings[["geometry"]],
            geometric_mean_freq_hz=500,
            trees=gpd.GeoDataFrame(geometry=crowns, crs=crs) if crowns else None,
            reflections=0,
            cell_size=CELL,
            default_height=None,
            source_spacing=5,
            target_noise_db=FLOOR_DB,
            output="receivers",
            max_workers=max_workers,
        ).to_crs(crs)
        i, j = np.floor((shapely.get_coordinates(heard.geometry.array) - (x0, y0)) / CELL + 0.5).astype(int).T
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        np.maximum.at(level, (j[ok], i[ok]), heard.noise_level.to_numpy()[ok])
    load = np.clip((level - QUIET_DB) / (LOUD_DB - QUIET_DB), 0, 1)
    inside = cover(buildings.geometry.array, Grid(x0 - CELL / 2, y0 - CELL / 2, CELL, nx, ny))
    # Nothing is heard inside a building: its cells borrow the level from the open ground beside it.
    support = ndimage.gaussian_filter((~inside).astype(float), 1.5)
    beside = ndimage.gaussian_filter(np.where(inside, 0.0, load), 1.5)
    load = np.divide(beside, support, out=load, where=inside & (support > 1e-6))
    row, col = ((np.arange((n - 1 - 2 * BORROW) * CELL // FINE) + 0.5) * FINE / CELL + BORROW for n in (ny, nx))
    return ndimage.map_coordinates(load, np.meshgrid(row, col, indexing="ij"), order=1, mode="nearest")


def _hexagons(xy, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Hexagon of every point and the hexagons themselves, each of the area ``size`` squared."""
    r = size * np.sqrt(2 / (3 * np.sqrt(3)))  # circumradius
    q, p = (np.sqrt(3) / 3 * xy[:, 0] - xy[:, 1] / 3) / r, 2 / 3 * xy[:, 1] / r
    cube = np.round([q, p, -q - p])
    worst = np.abs(cube - [q, p, -q - p]).argmax(axis=0)
    cube[0] = np.where(worst == 0, -cube[1] - cube[2], cube[0])
    cube[1] = np.where(worst == 1, -cube[0] - cube[2], cube[1])
    keys, index = np.unique(cube[:2].T.astype(int), axis=0, return_inverse=True)
    x, y = r * np.sqrt(3) * (keys[:, 0] + keys[:, 1] / 2), r * 1.5 * keys[:, 1]
    angle = np.radians(60 * np.arange(6) - 30)
    rings = np.stack([x[:, None] + r * np.cos(angle), y[:, None] + r * np.sin(angle)], axis=-1)
    return index.ravel(), shapely.polygons(rings)
