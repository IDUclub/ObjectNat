"""Ecological network of a territory: cores, nodes, corridors between them and the places where they break."""

from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from shapely.geometry.base import BaseGeometry

from objectnat import config
from objectnat.methods.ecology import _elements
from objectnat.methods.ecology._axes import bank_axes, join_water_axes, open_banks, river_axes
from objectnat.methods.ecology._grid import (
    Grid,
    coarse,
    cover,
    disc,
    open_water,
    opened,
    outline,
    patches,
    sample,
    single_trees,
    within,
)
from objectnat.methods.ecology._routes import (
    LinkNetwork,
    cross_links,
    dry_route,
    end_links,
    grid_graph,
    loop_links,
    park_links,
    path_metres,
    refine,
    routes,
    runs_of,
    sections,
    straight_paths,
    tree_links,
)
from objectnat.methods.ecology.scales import STEP, NetworkScale
from objectnat.methods.utils.buildings import DEFAULT_STOREYS, building_storeys
from objectnat.methods.utils.inputs import check_positive, read_area, read_layer
from objectnat.methods.utils.raster import Raster

logger = config.logger

MARGIN = 500  # metres around the territory that the network looks at, or the width of a corridor if it is wider
OPEN = 0.5  # steppe and meadows count half: they are no gap, but no wood either
STATES = ("holds", "weak", "broken")
CROWN = 3.6  # metres: radius of the crown of a single tree, 40 m2
STREET_HALF = 20  # metres from the centre line of a street that are the street and not a courtyard
PUBLIC_HA = 1  # a park of this area is public even if no street touches it
PUBLIC_STREETS = (
    "motorway trunk primary secondary tertiary unclassified residential living_street pedestrian road"
).split()
MAX_CELLS = 400_000_000
# ESA WorldCover classes
GREEN_CLASSES, BUILT_CLASSES, WATER_CLASSES = (10, 20, 30), (50,), (0, 80)
HOMES = (
    "apartments residential house dormitory detached semidetached_house terrace bungalow farm cabin static_caravan"
).split()
NATURE = ["", "1", "1a", "1b", "2", "3", "4", "5", "6", "97"]  # OSM protect_class of nature: IUCN I-VI, Natura 2000
CORRIDOR_COLUMNS = [
    "link", "start", "end", "kind", "state", "level", "loop", "green", "green_min", "water", "along_water", "built"
]  # fmt: skip


class EcologicalNetwork(NamedTuple):
    """
    Result of :func:`get_ecological_network`.

    Attributes:
        elements: Polygons of the cores (``kind="core"``) and of the parks that serve homes far from them
            (``kind="node"``) with ``area_ha`` and ``level``, the level of the network that needs them most.
        corridors: Lines cut where their state changes. ``kind`` is ``axis`` (a river, its bank or a corridor of the
            level above), ``corridor`` (joins two elements) or ``cross`` (runs through housing far from the network);
            ``state`` is ``holds``, ``weak`` or ``broken`` by the share of greenery in the band (``green``,
            ``green_min``); parts of one corridor share ``link``; ``start`` and ``end`` are indexes of
            ``elements``, -1 at an axis or another corridor; ``loop`` marks second routes; ``water``, ``along_water``
            and ``built`` are shares of the way over water, beside it and through buildings.
        background: Polygons that explain the map: ``open_land`` (steppe, meadows) and, in a region, ``forest``.
        summary: Counts, core area, kilometres by state and shares of homes near the network.
        scale: The sizes used.
    """

    elements: gpd.GeoDataFrame
    corridors: gpd.GeoDataFrame
    background: gpd.GeoDataFrame
    summary: dict
    scale: NetworkScale


def get_ecological_network(
    territory: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry,
    greenery: gpd.GeoDataFrame,
    *,
    land_cover: Raster | None = None,
    buildings: gpd.GeoDataFrame | None = None,
    water: gpd.GeoDataFrame | None = None,
    waterways: gpd.GeoDataFrame | None = None,
    streets: gpd.GeoDataFrame | None = None,
    railways: gpd.GeoDataFrame | None = None,
    industry: gpd.GeoDataFrame | None = None,
    trees: gpd.GeoDataFrame | None = None,
    reserves: gpd.GeoDataFrame | None = None,
    scale: str | NetworkScale = "city",
    parent: EcologicalNetwork | None = None,
    served_area: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    floor_area_column: str | None = None,
    default_storeys: float = DEFAULT_STOREYS,
    max_workers: int | None = None,
) -> EcologicalNetwork:
    """
    Build the ecological network of a region, a city or a district: green cores, corridors between them along water
    and existing greenery, and the places where the corridors are weak or broken.

    Cores are wide pieces of woods, parks and protected nature. Where many people live far from every core, the
    largest park nearby becomes a node. Banks of wide water and the course of long rivers are axes. All of them are
    joined by the cheapest tree of corridors over a resistance raster, where greenery and banks are cheap and
    buildings, roads and railways are dear; loops are added where the tree makes a long way round, and cross links
    where dense housing is left aside. Every corridor is cut into parts by the share of greenery in its band.

    Levels nest: pass the network of the region as ``parent`` of a city and that of the city as ``parent`` of its
    district. What holds the level above then holds this one too.

    Layers may be in any CRS and carry OpenStreetMap tags as columns, as ``iduedu.get_osm_features`` returns them; a
    missing column is treated as empty. They should reach 500 m beyond the territory, 1 km for a region.

    Args:
        territory:
            Polygons of the territory as a GeoDataFrame, GeoSeries or geometry in the CRS of greenery.
        greenery (gpd.GeoDataFrame):
            Green polygons. ``natural=wood``, ``landuse=forest`` and ``leisure=park|garden`` count as woods,
            ``landuse=allotments`` as private gardens, everything else as open land.
        land_cover (Raster | None, optional):
            Land cover with the class codes of ESA WorldCover, in any CRS: finds greenery that is not mapped.
            Required for the region, where it also gives built-up land and water.
        buildings (gpd.GeoDataFrame | None, optional):
            Building polygons; ``building`` and ``building:levels`` tell homes and their floor area.
        water (gpd.GeoDataFrame | None, optional):
            Water polygons; seas and lakes missing in them come from ``land_cover``. ``None`` takes all water from it.
        waterways (gpd.GeoDataFrame | None, optional):
            Lines of rivers, canals and streams with ``waterway``, ``name`` and ``tunnel``.
        streets (gpd.GeoDataFrame | None, optional):
            Street lines with ``highway``; those in tunnels are left out.
        railways (gpd.GeoDataFrame | None, optional):
            Railway lines.
        industry (gpd.GeoDataFrame | None, optional):
            Industrial land; used in a district, where a bank inside it is no axis.
        trees (gpd.GeoDataFrame | None, optional):
            Single trees as points and tree rows as lines. They draw corridors to green streets and count in the state
            of a corridor, but make no cores or nodes.
        reserves (gpd.GeoDataFrame | None, optional):
            Protected nature, a core whatever grows there. With ``protect_class`` only classes of nature are taken.
        scale (str | NetworkScale, optional):
            ``"region"``, ``"city"``, ``"district"`` or own sizes. Defaults to ``"city"``.
        parent (EcologicalNetwork | None, optional):
            Network of the level above.
        served_area:
            Part of the territory whose homes the network serves, when the territory includes surroundings. Defaults
            to the whole territory. Accepts the same types as ``territory``.
        floor_area_column (str | None, optional):
            Column of ``buildings`` with the floor area of homes, m2, instead of the tags.
        default_storeys (float, optional):
            Storeys of homes without ``building:levels`` or ``height``.
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        (EcologicalNetwork): Elements, corridors, background and a summary in the CRS of ``territory``.

    Raises:
        ValueError: If ``territory`` is empty, ``scale`` is unknown, the region has no ``land_cover`` or the grid
            is too large for the scale.
    """
    scale = _scale(scale)
    if land_cover is None and not scale.use_buildings:
        raise ValueError("land_cover is required at the region level: it gives built-up land and woods")
    check_positive(default_storeys=default_storeys)
    if max_workers is not None:
        check_positive(max_workers=max_workers)
    greenery = _mixed_layer(greenery, "greenery", ("Polygon",))
    crs, area = _local_territory(territory, greenery.crs)
    result_crs = getattr(territory, "crs", greenery.crs)
    served = area if served_area is None else read_area(served_area, "served_area", shapely_crs=greenery.crs, crs=crs)
    grid = _grid(area, scale, max_workers)

    layers = _Layers(crs, area.buffer(max(MARGIN, scale.band)))
    streets = layers.lines(streets, "streets")
    streets = streets[_tag(streets, "tunnel").isin(["", "no"]) & _tag(streets, "location").ne("underground")]
    streets = streets.assign(road=_tag(streets, "highway").str.removesuffix("_link"))
    waterways = layers.lines(waterways, "waterways")
    waterways = waterways.assign(name=_tag(waterways, "name"), waterway=_tag(waterways, "waterway"))
    buildings = layers.polygons(buildings, "buildings")
    buildings = buildings[_tag(buildings, "building").ne("no")]
    industry = layers.polygons(industry, "industry")

    greens = layers.near(greenery)
    land = _land(layers, grid, scale, greens, water, buildings, land_cover, area)
    land["public"], land["yard"] = _public_land(land, greens, streets, grid, scale)
    held = None if parent is None else _above(parent.elements, area, crs)
    massif, massif_ha = _cores(land, layers.polygons(reserves, "reserves"), waterways, streets, held, grid, scale)
    if scale.use_buildings:
        home, floor = _homes(buildings, served, floor_area_column, default_storeys)
    else:
        j, i = np.nonzero(land["built"] & cover([served], grid))
        home = np.column_stack([grid.x0 + (i + 0.5) * grid.cell, grid.y0 + (j + 0.5) * grid.cell])
        floor = np.full(len(home), float(grid.cell**2))
    node, node_ha, picked, first, reach = _elements.nodes(land, massif, home, floor, grid, scale)
    logger.debug(f"Ecological network: {len(massif_ha)} cores, {len(picked)} nodes")

    # Trees along a street make it a better corridor, but they are no park: cores and nodes are already found.
    points = single_trees(_mixed_layer(trees, "trees", ("Point", "LineString"), crs=crs), crs).clip(
        layers.around.bounds
    )
    crowns = cover(shapely.buffer(points.geometry.array, CROWN, quad_segs=4), grid) & ~land["built"] & ~land["water"]
    ground = {**land, "green": land["green"] | crowns, "wood": land["wood"] | crowns}
    share = {key: coarse(ground[key]) for key in ("green", "wood", "garden", "built", "water", "inside", "yard")}
    cells = Grid(grid.x0, grid.y0, scale.routing_cell, grid.nx // STEP, grid.ny // STEP, max_workers)
    resistance, stream, bank = _resistance(share, streets, layers.lines(railways, "railways"), waterways, grid, scale)
    passable = np.isfinite(resistance)

    label = np.zeros(resistance.shape, dtype=int)
    found = [("core", massif, n, massif_ha[n - 1]) for n in range(1, len(massif_ha) + 1)]
    found += [("node", node, n, node_ha[n - 1]) for n in picked]
    boxes = {id(massif): ndimage.find_objects(massif), id(node): ndimage.find_objects(node)}
    elements, groups = [], {}
    for kind, labels, n, ha in found:
        box = boxes[id(labels)][n - 1]
        taken = _coarse_patch(labels, n, box, label.shape) & passable
        if not taken.any():
            continue  # a sliver of a core, cut off by the boundary: smaller than a routing cell
        elements.append({"kind": kind, "area_ha": float(ha), "geometry": outline(labels[box] == n, grid, box)})
        label[taken] = len(elements)
        groups[len(elements) - 1] = np.flatnonzero(taken.ravel())

    axes = bank_axes(share["water"] >= 0.5, share["inside"] >= 0.5, share["built"], scale, max_workers)
    closed = None
    if scale.industry_run < np.inf:
        closed = coarse(cover(industry.geometry.buffer(scale.bank).array, grid)) >= 0.5
        axes = open_banks(axes, closed.ravel(), scale)
    if scale.canal or scale.rivers:
        rivers = waterways[waterways.waterway.isin(["river", "canal"])]
        rivers = rivers[~_tag(rivers, "tunnel").isin(["yes", "culvert"])]
        axes += river_axes(rivers, area, share["water"] >= 0.5, cells, scale)
    axes = join_water_axes(axes, passable & ((stream > 0.2) | bank | (share["water"] >= 0.5)), closed, scale)
    n_water = len(axes)
    trunks = None if parent is None else _above(parent.corridors, area, crs)
    if trunks is not None:
        axes += _inherited(trunks, axes, label, resistance, parent.scale.band, cells, scale)
    axes, by_water = _add_axes(axes, n_water, label, groups, passable, len(elements))

    graph = grid_graph(resistance, cells.cell)
    sea = ndimage.uniform_filter(share["water"].astype("float32"), size=int(3 * scale.band / cells.cell))
    sea = sea.ravel() > 0.65
    pairs = _pairs(graph, groups, label, sea, scale)
    parks = [groups[n] for n in range(len(elements))]
    occupied = LinkNetwork(parks, axes, resistance.shape, scale, max_workers)
    endpoints = np.where((label > 0) & (label <= len(parks)), label - 1, -1)
    links = tree_links(pairs, groups, occupied, resistance) if len(pairs) else pairs
    # Parks come first: a bank is joined to another bank only where its end has found no park.
    to_park = pairs.group_a < len(parks)
    links = loop_links(pairs[to_park], links, occupied, resistance, sea)
    links = end_links(axes, links, occupied, resistance, sea, endpoints)
    links = loop_links(pairs[~to_park], links, occupied, resistance, sea)
    links = park_links(parks, links, occupied, resistance, sea, endpoints)
    logger.debug(f"Ecological network: {len(axes)} axes, {len(links)} corridors of {len(pairs)} routes")

    network = occupied.count > 0
    people = _on_grid(home, floor, cells)
    before = _served(network, people, scale.cross_reach, cells.cell, max_workers)
    crossing = cross_links(graph, network, people, scale, max_workers) if network.any() and people.any() else []
    for path in crossing:
        network.ravel()[path] = True

    corridors = _corridor_sections(
        axes,
        by_water,
        links,
        crossing,
        label,
        share,
        (stream > 0.2) | bank,
        resistance,
        cells,
        scale,
        len(elements),
        crs,
    )
    elements = gpd.GeoDataFrame(elements, columns=["kind", "area_ha", "geometry"], geometry="geometry", crs=crs)
    elements.insert(2, "level", scale.level)
    if parent is not None:
        _inherit_level(corridors, trunks, parent.scale.band / 2, shapely.length)
        _inherit_level(elements, held, 0, shapely.area)

    metres = shapely.length(shapely.intersection(corridors.geometry.array, served))
    own = elements[elements.kind.eq("core") & elements.intersects(served)]
    total = floor.sum()
    summary = {
        "cores": len(own),
        "core_ha": float(own.area_ha.sum()),
        "nodes": len(picked),
        "corridors": len(links),
        "axes": len(axes),
        "cross_links": len(crossing),
        **{f"{state}_km": float(metres[corridors.state == state].sum() / 1e3) for state in STATES},
        "homes_near_cores": float(floor[first].sum() / total) if total else np.nan,
        "homes_near_elements": float(floor[reach].sum() / total) if total else np.nan,
        "homes_near_network": _served(network, people, scale.cross_reach, cells.cell, max_workers),
        "homes_near_network_without_cross_links": before,
    }
    background = _background(land, massif, grid, scale, crs)
    return EcologicalNetwork(
        elements.to_crs(result_crs),
        corridors.to_crs(result_crs),
        background.to_crs(result_crs),
        summary,
        scale,
    )


def _scale(scale) -> NetworkScale:
    if isinstance(scale, NetworkScale):
        return scale
    if scale not in ("region", "city", "district"):
        raise ValueError(f"scale must be 'region', 'city', 'district' or a NetworkScale, got {scale!r}")
    return getattr(NetworkScale, scale)()


def _grid(area, scale, max_workers=None) -> Grid:
    cell = scale.routing_cell
    bounds = np.array(area.buffer(max(MARGIN, scale.band)).bounds)
    x0, y0 = np.floor(bounds[:2] / cell) * cell
    nx, ny = np.ceil((bounds[2:] - (x0, y0)) / cell).astype(int) * STEP
    if nx * ny > MAX_CELLS:
        raise ValueError(
            f"The territory takes {nx * ny / 1e6:.0f} million cells of {scale.cell_size} m at the {scale.level} level; "
            "take a level above or a larger cell_size"
        )
    return Grid(x0, y0, scale.cell_size, int(nx), int(ny), max_workers)


def _tag(gdf, name) -> pd.Series:
    """Values of a tag as text, empty where the tag or the whole column is missing."""
    if name not in gdf:
        return pd.Series("", index=gdf.index, dtype=object)
    values = gdf[name].astype(object)
    return values.where(values.notna(), "").astype(str)


def _local_territory(territory, source_crs):
    """Read the territory and project it to its UTM zone."""
    geometry = read_area(territory, "territory", shapely_crs=source_crs)
    if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("territory must contain a non-empty polygon")
    crs = territory.crs if isinstance(territory, (gpd.GeoDataFrame, gpd.GeoSeries)) else source_crs
    area = gpd.GeoSeries([geometry], crs=crs)
    local_crs = area.estimate_utm_crs()
    return local_crs, area.to_crs(local_crs).iloc[0]


def _mixed_layer(table, name, kinds, crs=None):
    """Read selected geometries, allowing other OSM feature types in the same table."""
    if crs is not None and (table is None or (isinstance(table, (gpd.GeoDataFrame, gpd.GeoSeries)) and table.empty)):
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    if isinstance(table, (gpd.GeoDataFrame, gpd.GeoSeries)):
        geometry = table.geometry if isinstance(table, gpd.GeoDataFrame) else table
        types = geometry.geom_type.str.removeprefix("Multi").str.replace("LinearRing", "LineString")
        table = table[types.isin(kinds) | types.isna() | geometry.is_empty]
    return read_layer(table, name, crs=crs, kinds=kinds)


class _Layers:
    """Brings input layers to the local CRS and to the surroundings of the territory."""

    def __init__(self, crs, around):
        self.crs, self.around = crs, around

    def near(self, table):
        """Features near the territory, in the local CRS."""
        if table.crs != self.crs:
            table = table.to_crs(self.crs)
        box = shapely.box(*self.around.bounds)
        return table.iloc[np.sort(table.sindex.query(box, predicate="intersects"))].reset_index(drop=True)

    def _near(self, table, name, kind):
        return self.near(_mixed_layer(table, name, (kind,), crs=self.crs))

    def lines(self, table, name):
        """Lines near the territory."""
        return self._near(table, name, "LineString")

    def polygons(self, table, name):
        """Valid polygons near the territory."""
        return self._near(table, name, "Polygon")


def _land(layers, grid, scale, greens, water, buildings, land_cover, area) -> dict[str, np.ndarray]:
    """Masks of land cover on the fine grid."""
    around = cover([layers.around], grid)

    def seen(classes):
        nothing = np.zeros(around.shape, dtype=bool)
        return nothing if land_cover is None else sample(land_cover, classes, grid, layers.crs)

    built = cover(buildings.geometry.array, grid) if scale.use_buildings else seen(BUILT_CLASSES)
    water = layers.polygons(water, "water")
    wet = cover(water.geometry.array, grid) & around
    if water.empty or not scale.use_buildings:
        wet |= seen(WATER_CLASSES if not scale.use_buildings else (80,))
    elif land_cover is not None:
        wet |= open_water(land_cover, wet, grid, layers.crs) & around
    free = ~built & ~wet
    woods = (
        _tag(greens, "natural").eq("wood")
        | _tag(greens, "landuse").eq("forest")
        | _tag(greens, "leisure").isin(["park", "garden"])
    )
    green = (cover(greens.geometry.array, grid) & around) | seen((*GREEN_CLASSES, *scale.core_classes))
    wood = (cover(greens.geometry.array[woods], grid) & around) | seen(scale.core_classes)
    garden = cover(greens.geometry.array[_tag(greens, "landuse").eq("allotments")], grid) & around
    return {
        "built": built,
        "water": wet,
        "green": green & free,
        "wood": wood & free,
        "garden": garden,
        "inside": cover([area], grid),
        "density": ndimage.uniform_filter(built.astype("float32"), size=int(scale.texture / grid.cell)),
    }


def _public_land(land, greens, streets, grid, scale) -> tuple[np.ndarray, np.ndarray]:
    """Masks of public parks and of courtyards: land among houses away from streets, parks and banks."""
    if not scale.use_buildings:
        return np.ones(land["wood"].shape, dtype=bool), np.zeros(land["wood"].shape, dtype=bool)
    way = streets[streets.road.isin(PUBLIC_STREETS)]
    way = cover(way.buffer(STREET_HALF + grid.cell / 2).array, grid)
    parks = _tag(greens, "leisure").isin(["park", "garden"]) & ~_tag(greens, "access").isin(["private", "no"])
    parks |= _tag(greens, "landuse").isin(["forest", "cemetery", "recreation_ground"])
    label, ha = patches(cover(greens.geometry.array[parks], grid), 0, grid.cell)
    # A garden that no street touches lies inside a block and is a courtyard, unless it is large.
    known = ha >= PUBLIC_HA
    known[np.unique(label[way & (label > 0)]) - 1] = True
    public = np.r_[False, known][label]
    bank = within(land["water"], scale.bank, grid.cell, grid.max_workers)
    yard = (land["density"] >= _elements.PRIVATE) & ~way & ~public & ~bank & ~land["built"] & ~land["water"]
    return public, yard


def _cores(land, reserves, waterways, streets, held, grid, scale) -> tuple[np.ndarray, np.ndarray]:
    """Labels and areas of the cores: woods, protected nature, green floodplains and what the level above holds."""
    cell, inside, built, water = grid.cell, land["inside"], land["built"], land["water"]
    public = ~land["garden"] & (land["density"] < _elements.PRIVATE)
    wild = land["wood"] & public
    sure = np.zeros(inside.shape, dtype=bool)
    if scale.use_reserves and len(reserves):
        reserves = reserves[_tag(reserves, "protect_class").isin(NATURE)]
        mask, sure = _elements.protected(reserves, inside, built, grid, scale)
        wild |= mask & land["green"] & public
    # Ponds and channels inside a park do not cut it: only water at least half a core wide is its edge.
    wide = opened(water, scale.massif_width / 2, cell, grid.max_workers) & water
    if scale.wet:
        river = cover(waterways[waterways.waterway.eq("river")].buffer(cell).array, grid)
        wild |= land["green"] & within(water | river, scale.wet, cell, grid.max_workers) & public
        wide &= patches(water, scale.axis_ha, cell)[0] > 0  # ponds belong to the core, the main water is its edge
    wild |= water & ~wide
    if held is not None:
        sure |= cover(held.geometry.array, grid) & inside & ~built & ~wide
    roads = streets[streets.road.isin(["motorway", "trunk", "primary", "secondary", "tertiary"])]
    roads = cover(roads.buffer(0.75 * cell).array, grid) if scale.split_ha < np.inf else None
    return _elements.massifs({**land, "wild": wild}, wide, sure, roads, scale, cell, grid.max_workers)


def _homes(buildings, served, floor_area_column, default_storeys) -> tuple[np.ndarray, np.ndarray]:
    """Centroids of homes in the served area and their floor area."""
    if floor_area_column is not None:
        if floor_area_column not in buildings:
            if buildings.empty:
                return np.empty((0, 2)), np.empty(0)
            raise ValueError(f"buildings have no column {floor_area_column!r}")
        floor = pd.to_numeric(buildings[floor_area_column], errors="coerce").fillna(0)
        use = floor.gt(0)
    else:
        storeys = building_storeys(buildings, None)
        kind = _tag(buildings, "building")
        known = np.isfinite(storeys)
        use = kind.isin(HOMES) | (kind.eq("yes") & known) | ("building" not in buildings)
        floor = buildings.area * np.where(known, storeys, default_storeys)
    shapely.prepare(served)
    use &= shapely.intersects(served, buildings.geometry.array)
    return shapely.get_coordinates(shapely.centroid(buildings.geometry.array[use])), floor[use].to_numpy(float)


def _resistance(share, streets, railways, waterways, grid, scale):
    """Resistance of routing cells to a corridor, the share of streams in them and the banks of water."""
    cell = scale.routing_cell

    def strip(lines, metres):
        return coarse(cover(lines.buffer(metres).array, grid))

    road = strip(streets[streets.road.isin(["motorway", "trunk", "primary"])], max(15, 0.5 * grid.cell))
    rail = strip(railways, max(10, 0.5 * grid.cell))
    stream = strip(waterways, max(40, 0.75 * grid.cell))
    bank = within(share["water"] >= 0.5, scale.bank, cell, grid.max_workers) & (share["water"] < 0.5)
    if scale.along_streets:  # between houses the green street wins, be it an avenue or not
        cost = 6 - 2.5 * share["green"] - 2.5 * share["wood"] + 50 * share["built"] + 1 * road + 6 * rail
    else:
        cost = 4 - 1.5 * share["green"] - 1.5 * share["wood"] + 1.0 * share["garden"] + 50 * share["built"]
        cost = cost + 8 * road + scale.rail_resistance * rail
    cost = np.where((stream > 0.2) | bank, 0.5 * cost, cost) + scale.yard_resistance * share["yard"]
    cost = np.where(share["water"] >= 0.5, 12.0, cost)
    near = (share["inside"] > 0) | within(share["inside"] > 0, scale.band, cell, grid.max_workers)
    return np.where(near, cost, np.inf), stream, bank


def _coarse_patch(labels, n, box, shape) -> np.ndarray:
    """Routing cells taken by the labelled patch ``n`` that lies in ``box`` of the fine grid."""
    y, x = (slice(b.start // STEP * STEP, -(-b.stop // STEP) * STEP) for b in box)
    share = coarse(labels[y, x] == n)
    at = tuple(slice(b.start // STEP, b.start // STEP + size) for b, size in zip((y, x), share.shape))
    cells = np.zeros(shape, dtype=bool)
    cells[at] = share >= 0.3
    return cells


def _above(gdf, area, crs) -> gpd.GeoDataFrame:
    """The part of a layer of the level above that lies in the territory."""
    gdf = gdf.to_crs(crs)
    gdf = gdf[gdf.intersects(shapely.box(*area.bounds))].copy()
    gdf.geometry = shapely.intersection(shapely.make_valid(gdf.geometry.array), area)
    return gdf[~gdf.is_empty]


def _inherited(trunks, axes, label, resistance, band, cells, scale) -> list[np.ndarray]:
    """Corridors of the level above as axes of this one, except where an axis here already carries them."""
    merged = shapely.line_merge(trunks.dissolve("link").geometry.array)
    lines = [part for part in shapely.get_parts(merged) if part.length > scale.band]
    taken, found = label > 0, []
    for axis in axes:
        taken.ravel()[axis] = True
    reach = band / 4
    for path in refine(lines, resistance, band, cells, scale.turn * scale.band / cells.cell):
        y, x = np.divmod(path, taken.shape[1])
        pad = int(np.ceil(reach / cells.cell))
        top, left = max(y.min() - pad, 0), max(x.min() - pad, 0)
        nearby = within(taken[top : y.max() + pad + 1, left : x.max() + pad + 1], reach, cells.cell, cells.max_workers)
        free = ~nearby[y - top, x - left]
        branches = []
        for run in runs_of(free):
            if not free[run[0]]:
                continue
            a, b = run[0], run[-1]
            if a == 0 and b == len(path) - 1:
                branch = path
            else:
                branch = _join_trimmed(path, a, b, taken, resistance, reach, cells.cell)
            if len(branch) > 1:
                branches.append(branch)
        for branch in branches:
            taken.ravel()[branch] = True
        found.extend(branches)
    return found


def _join_trimmed(path, a, b, occupied, resistance, reach, cell):
    """Join each trimmed end to a cell on the line or element that replaces it."""
    head = _join_cell(path[a], occupied, resistance, reach, cell) if a else path[:1]
    tail = _join_cell(path[b], occupied, resistance, reach, cell) if b < len(path) - 1 else path[-1:]
    head = head[:0:-1] if head is not None else path[:a]
    tail = tail[1:] if tail is not None else path[b + 1 :]
    return np.r_[head, path[a : b + 1], tail]


def _join_cell(start, occupied, resistance, reach, cell):
    """A short local route to the actual occupied cells beside a trimmed segment."""
    height, width = occupied.shape
    y, x = divmod(start, width)
    pad = int(np.ceil(reach / cell)) + 2
    top, left = max(0, y - pad), max(0, x - pad)
    box = (slice(top, min(height, y + pad + 1)), slice(left, min(width, x + pad + 1)))
    local = resistance[box]
    targets = np.flatnonzero(occupied[box] & np.isfinite(local))
    if not targets.size:
        return None
    source = (y - top) * local.shape[1] + x - left
    found = routes(grid_graph(local, cell), {0: [source], 1: targets})
    found = found[found.group_a == 0]
    if found.empty:
        return None
    path = found.path.iloc[0]
    if path_metres(path, local.shape[1], cell) > reach + 2 * cell:
        return None
    return (path // local.shape[1] + top) * width + path % local.shape[1] + left


def _add_axes(axes, n_water, label, groups, passable, n) -> tuple[list[np.ndarray], list[bool]]:
    """Make the axes elements of the network: their cells outside the cores go to ``label`` and ``groups``."""
    kept, by_water = [], []
    for k, axis in enumerate(axes):
        # A river inside a core is that core; an axis that lies wholly on earlier ones adds nothing.
        free = axis[label.ravel()[axis] == 0]
        if not passable.ravel()[free].any():
            continue
        groups[n + len(kept)] = free
        kept.append(axis)
        by_water.append(k < n_water)
        label.ravel()[free] = n + len(kept)
    return kept, by_water


def _pairs(graph, groups, label, sea, scale) -> pd.DataFrame:
    """Cheapest routes between all elements, without causeways across open water."""
    if len(groups) < 2:
        return pd.DataFrame(columns=["group_a", "group_b", "cost", "path", "metres", "through", "tree"])
    pairs = routes(graph, groups)
    pairs = pairs[pairs.group_a < pairs.group_b].reset_index(drop=True)
    dry = np.array([dry_route(path, sea, scale) for path in pairs.path], dtype=bool)
    pairs = pairs[dry].reset_index(drop=True)
    flat, width = label.ravel(), label.shape[1]
    pairs["metres"] = [path_metres(p, width, scale.routing_cell) for p in pairs.path]
    pairs["through"] = [
        len(set(flat[p]) - {0, a + 1, b + 1}) for p, a, b in zip(pairs.path, pairs.group_a, pairs.group_b)
    ]
    return pairs


def _on_grid(xy, weights, cells) -> np.ndarray:
    column, line = np.floor((xy - (cells.x0, cells.y0)) / cells.cell).astype(int).T
    ok = (column >= 0) & (column < cells.nx) & (line >= 0) & (line < cells.ny)
    flat = np.bincount((line * cells.nx + column)[ok], weights=weights[ok], minlength=cells.nx * cells.ny)
    return flat.reshape(cells.ny, cells.nx)


def _served(network, people, reach, cell, max_workers) -> float:
    """Share of homes at most ``reach`` metres from the network."""
    total = people.sum()
    return float(people[within(network, reach, cell, max_workers)].sum() / total) if total else np.nan


def _corridor_sections(
    axes, by_water, links, crossing, label, share, along, cost, cells, scale, n_elements, crs
) -> gpd.GeoDataFrame:
    """Lines of the axes, corridors and cross links, cut where their state changes."""
    cell, flat = cells.cell, label.ravel()
    natural = np.clip(share["wood"] + OPEN * np.maximum(share["green"] - share["wood"], 0), 0, 1)
    disk = disc(scale.band / 2, cell).astype("float32")
    # Water is no gap, but neither greenery: the band is judged by its land.
    ground = np.clip(1 - share["water"] - (share["built"] if scale.along_streets else 0), 0, 1)
    on_land = ndimage.convolve(ground.astype("float32"), disk, mode="constant")
    natural = ndimage.convolve((natural * (1 - share["water"])).astype("float32"), disk, mode="constant")
    natural = (natural / np.maximum(on_land, 1)).ravel()
    wet, along, built = share["water"].ravel() >= 0.5, along.ravel(), share["built"].ravel()
    rows, lines = [], []

    def add(path, link, kind, ends=(-1, -1), loop=False):
        path, points, at = path
        for state, a, b in sections(path, natural, scale):
            part = path[a : min(b + 1, len(path))]
            if len(part) < 2:
                continue
            on_axis = kind == "axis"
            rows.append(
                (link, *ends, kind, STATES[state], scale.level, loop, float(natural[part].mean()),
                 float(natural[part].min()), 0.0 if on_axis else float(wet[part].mean()),
                 1.0 if on_axis else float(along[part].mean()), float(built[part].mean()))
            )  # fmt: skip
            line = shapely.LineString((points[at[a] : at[min(b, len(at) - 1)] + 1] + 0.5) * cell + (cells.x0, cells.y0))
            lines.append(shapely.simplify(line, 1e-3 * cell))

    # A corridor that runs beside an axis is that axis: only its part away from the bank is counted and drawn.
    on_axis = np.zeros(label.shape, dtype=bool)
    for axis in axes:
        on_axis.ravel()[axis] = True
    beside = within(on_axis, scale.band / 2, cell, cells.max_workers).ravel()

    def away(path):
        free = np.flatnonzero(~beside[path])
        if not free.size:
            return path[:0] if on_axis.ravel()[path[[0, -1]]].all() else path
        a = free[0] if on_axis.ravel()[path[0]] else 0
        b = free[-1] if on_axis.ravel()[path[-1]] else len(path) - 1
        return _join_trimmed(path, a, b, on_axis, cost, scale.band / 2, cell)

    drawn = [(n, axis, "axis", (-1, -1), False) for n, axis in enumerate(axes)]
    taken = flat > 0
    for n, link in enumerate(links.itertuples(), start=len(axes)):
        ends = tuple(int(g) if 0 <= g < n_elements else -1 for g in (link.group_a, link.group_b))
        if link.tree:
            paths = [away(link.path)]
        else:
            occupied = taken[link.path]
            shared = occupied[:-1] & occupied[1:]
            paths = [link.path[run[0] : run[-1] + 2] for run in runs_of(shared) if not shared[run[0]]]
        for path in paths:
            if len(path) > 1 and (flat[path] == 0).any():
                drawn.append((n, path, "corridor", ends, not link.tree))
        taken[link.path] = True
    for n, path in enumerate(crossing, start=len(axes) + len(links)):
        drawn.append((n, away(path), "cross", (-1, -1), False))
    drawn = [item for item in drawn if len(item[1]) > 1]
    follow = [kind == "axis" and by_water[n] for n, _, kind, _, _ in drawn]
    straight = straight_paths(
        [item[1] for item in drawn], follow, cost, scale.turn * scale.band / cell, scale.band / cell, cells.max_workers
    )
    for (n, _, kind, ends, loop), path in zip(drawn, straight):
        add(path, n, kind, ends, loop)
    corridors = gpd.GeoDataFrame(rows, columns=CORRIDOR_COLUMNS, geometry=lines, crs=crs)
    corridors["length_m"] = corridors.length
    return corridors


def _inherit_level(rows, above, metres, size) -> None:
    """Mark the parts that the levels above need: zooming in adds to the network and takes nothing away."""
    for level, group in above.groupby("level", sort=False):
        near = shapely.union_all(shapely.buffer(group.geometry.array, metres, quad_segs=4))
        common = size(shapely.intersection(rows.geometry.array, near))
        rows.loc[common >= 0.5 * size(rows.geometry.array), "level"] = level


def _background(land, massif, grid, scale, crs) -> gpd.GeoDataFrame:
    free = (massif == 0) & land["inside"]
    kinds = {
        "open_land": land["green"] & ~land["wood"] & ~land["garden"] & (land["density"] < _elements.PRIVATE) & free
    }
    if scale.split_ha < np.inf:  # the woods between the cores: the ground of a regional map
        kinds["forest"] = opened(land["wood"] & free, 5 * grid.cell, grid.cell)
    shapes = [outline(mask, grid) for mask in kinds.values()]
    background = gpd.GeoDataFrame({"kind": list(kinds)}, geometry=shapes, crs=crs)
    return background[~background.is_empty].reset_index(drop=True)
