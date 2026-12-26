"""Travel cost of every place as a raster: continuous isochrones and coverage without bands."""

from typing import Any, Iterable, Literal, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from iduedu import UrbanGraph, multi_source_dijkstra, multi_source_dijkstra_nearest_source
from shapely.geometry.base import BaseGeometry

from objectnat._rust import cells_within, travel_field  # pylint: disable=no-name-in-module
from objectnat.methods.accessibility._utils import (
    ReachedEdgeSpeeds,
    check_cutoff,
    geometry_edges,
    routing_table,
    timetable_kwargs,
)
from objectnat.methods.ecology._grid import Grid, cover
from objectnat.methods.utils.inputs import check_positive, read_area, read_layer
from objectnat.methods.utils.raster import Raster

BUILDING, CLOSED = 1, 2  # codes of travel_field: entered last, never entered


class CoverageRaster(NamedTuple):
    """
    Result of :func:`get_coverage_raster`: two rasters on one grid.

    Attributes:
        cost: Travel time (minutes) or distance (metres) from the cell to its nearest destination.
        zone: Position of that destination in the input table: ``destinations.iloc[int(value)]``.
    """

    cost: Raster
    zone: Raster


def _street_points(lines, spacing):
    """Points along the lines at most ``spacing`` apart, with the line of each and the share of its length."""
    count = np.maximum(np.ceil(shapely.length(lines) / spacing).astype(np.int64), 1) + 1
    line = np.repeat(np.arange(len(count)), count)
    share = (np.arange(len(line)) - np.repeat(np.cumsum(count) - count, count)) / (count[line] - 1)
    points = shapely.line_interpolate_point(lines[line], share, normalized=True)
    return shapely.get_coordinates(points), line, share


def _ends_cost(urban_graph, edges, cost, reverse):
    """Cost at both ends of the edges, infinite at an end that the edge cannot be walked from."""
    nodes = urban_graph.nodes_gdf.index
    at_node = cost.reindex(nodes).to_numpy(dtype=float, copy=True)
    at_node[~np.isfinite(at_node)] = np.inf
    from_start, from_end = at_node[nodes.get_indexer(edges["u"])], at_node[nodes.get_indexer(edges["v"])]
    if urban_graph.is_directed:
        column = urban_graph.edge_direction_column
        one_way = np.ones(len(edges), dtype=bool) if column is None else edges[column].to_numpy(dtype=bool)
        # a one-way street is entered at its start on the way out and left at its end on the way in
        (from_start if reverse else from_end)[one_way] = np.inf
    return from_start, from_end


def _along_streets(urban_graph, edges, ends, zone, weight, spacing):
    """Points along the edges with the cost there, from whichever end is cheaper."""
    xy, edge, share = _street_points(edges.geometry.to_numpy(), spacing)
    weight = edges[weight].to_numpy(dtype=float)[edge]
    forward, backward = ends[0][edge] + share * weight, ends[1][edge] + (1 - share) * weight
    zones = None
    if zone is not None:
        nodes = urban_graph.nodes_gdf.index
        at_node = zone.reindex(nodes, fill_value=-1).to_numpy()
        at_ends = [at_node[nodes.get_indexer(edges[end])][edge] for end in "uv"]
        zones = np.where(forward <= backward, *at_ends)
    return xy, np.minimum(forward, backward), zones


def _street_cells(xy, cost, zones, grid: Grid, metre: float):
    """Cheapest street point of every cell, with the step from it to the centre of the cell."""
    col = np.floor((xy[:, 0] - grid.x0) / grid.cell).astype(np.int64)
    row = np.floor((xy[:, 1] - grid.y0) / grid.cell).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
    col, row, xy, cost = col[inside], row[inside], xy[inside], cost[inside]
    centre = np.column_stack([grid.x0 + (col + 0.5) * grid.cell, grid.y0 + (row + 0.5) * grid.cell])
    cost = cost + np.hypot(*(centre - xy).T) * metre
    order = np.argsort(-cost, kind="stable")  # the last write into a cell is the cheapest
    cell = (row * grid.nx + col)[order]
    seeds = np.full(grid.ny * grid.nx, np.nan)
    seeds[cell] = cost[order]
    labels = None
    if zones is not None:
        labels = np.full(grid.ny * grid.nx, -1, dtype=np.int32)
        labels[cell] = zones[inside][order]
        labels = labels.reshape(grid.ny, grid.nx)
    return seeds.reshape(grid.ny, grid.nx), labels


def _surface(
    urban_graph: UrbanGraph,
    cost: pd.Series,
    zone: pd.Series | None,
    *,
    weight_value_cutoff,
    cell_size,
    mask,
    buildings,
    barriers,
    off_network_distance,
    reverse,
) -> tuple[Raster, Raster | None]:
    """Cost of the cells of a grid around the reached streets, and the zone each cell belongs to."""
    crs = urban_graph.nodes_gdf.crs
    limit = np.inf if weight_value_cutoff is None else float(weight_value_cutoff)
    reach = np.inf if off_network_distance is None else float(off_network_distance)
    metre = 1.0  # cost of a metre off the street
    if cost.name == "time_min":
        metre = 1.0 / ReachedEdgeSpeeds(urban_graph).for_nodes(cost.index[np.isfinite(cost)])

    edges = geometry_edges(urban_graph)
    edges = edges[~(edges.geometry.isna() | edges.geometry.is_empty)]
    ends = _ends_cost(urban_graph, edges, cost, reverse)
    walked = np.isfinite(np.minimum(*ends))
    xy, along, zones = _along_streets(
        urban_graph, edges[walked], [end[walked] for end in ends], zone, cost.name, cell_size / 2
    )
    reached = along <= limit
    if not reached.any():
        raise ValueError("no street is reached within weight_value_cutoff")
    if mask is not None:
        box = mask.bounds
    else:
        # nothing farther than this from a reached street can be reached
        margin = min(reach, (limit - along[reached].min()) / metre)
        margin = max(margin, cell_size) if np.isfinite(margin) else cell_size
        box = (*(xy[reached].min(axis=0) - margin), *(xy[reached].max(axis=0) + margin))
    x0, y0 = np.floor(box[0] / cell_size) * cell_size, np.floor(box[1] / cell_size) * cell_size
    size = [max(int(np.ceil((high - low) / cell_size)), 1) for low, high in ((x0, box[2]), (y0, box[3]))]
    grid = Grid(float(x0), float(y0), float(cell_size), *size)

    closed = np.zeros((grid.ny, grid.nx), dtype=np.uint8)
    if buildings is not None:
        closed[cover(buildings.geometry.to_numpy(), grid)] = BUILDING
    if barriers is not None:
        closed[cover([barriers], grid)] = CLOSED
    # Streets that are not reached in time are streets too, not land that a walk between the houses may cross.
    lines = edges.geometry.to_numpy()[~walked]
    lines = lines[shapely.intersects(lines, shapely.box(x0, y0, x0 + size[0] * cell_size, y0 + size[1] * cell_size))]
    col, row = np.floor((_street_points(lines, cell_size / 2)[0] - (x0, y0)) / cell_size).astype(np.int64).T
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
    closed[row[inside], col[inside]] = CLOSED
    seeds, labels = _street_cells(xy, along, zones, grid, metre)
    values, labels = travel_field(seeds, closed, cell_size * metre, limit, labels=labels)
    if np.isfinite(reach):
        # The straight distance, not the length of the walk: a limit on the walk would tear the field where the
        # walk from one street runs out and another one takes over.
        values[~cells_within(np.isfinite(seeds) & (seeds <= limit), int((reach / cell_size) ** 2))] = np.nan
    if mask is not None:
        values[~cover([mask], grid)] = np.nan

    transform = (grid.cell, 0.0, grid.x0, 0.0, -grid.cell, grid.y0 + grid.ny * grid.cell)
    zone_raster = None
    if labels is not None:
        found = np.where(np.isnan(values), np.nan, labels.astype(float))
        zone_raster = Raster(found[::-1], transform, crs)
    return Raster(values[::-1], transform, crs), zone_raster


def _check(weight_type, weight_value_cutoff, cell_size, off_network_distance):
    if weight_type not in {"time_min", "length_meter"}:
        raise ValueError(f"Unsupported weight_type={weight_type!r}")
    check_cutoff(weight_value_cutoff)
    check_positive(cell_size=cell_size)
    if off_network_distance is not None:
        check_positive(off_network_distance=off_network_distance)


def _areas(mask, buildings, barriers, *, source_crs, crs) -> dict:
    return {
        "mask": None if mask is None else read_area(mask, "mask", shapely_crs=source_crs, crs=crs),
        "buildings": None if buildings is None else read_layer(buildings, "buildings", crs=crs, kinds=("Polygon",)),
        "barriers": None if barriers is None else read_area(barriers, "barriers", shapely_crs=source_crs, crs=crs),
    }


def get_isochrone_raster(
    urban_graph: UrbanGraph,
    *,
    origins: pd.DataFrame | gpd.GeoSeries | None = None,
    origin_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    weight_value_cutoff: float | None = None,
    cell_size: float = 5.0,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    buildings: gpd.GeoDataFrame | None = None,
    barriers: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    off_network_distance: float | None = 150.0,
    departure_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
) -> Raster:
    """
    Travel time or distance from the origins to every cell of a grid: an isochrone as a smooth raster, without bands.

    The cost is known at every point of every street, not only at the crossings. From the streets people walk on to
    the places between them, around ``buildings`` and ``barriers``. A walk off the street ends at the next street, so
    it never becomes a shortcut that the network does not have.

    Args:
        urban_graph: City graph with node and edge tables.
        origins: Origin objects. Ids in ``graph_node_column`` are used if present, otherwise geometries are snapped to
            the nearest nodes. With several origins a cell has the cost from the nearest one. Pass either this or
            ``origin_nodes``.
        origin_nodes: Node ids of the origins, used instead of ``origins``.
        graph_node_column: Name of the column with node ids in ``origins``.
        weight_type: ``"time_min"`` for minutes or ``"length_meter"`` for metres.
        weight_value_cutoff: Largest cost. ``None`` covers everything that can be reached.
        cell_size: Cell side in metres. Yards need 5 m or less, a whole city 10 to 20 m.
        mask: Area of the raster. Without it the grid surrounds the reached streets.
        buildings: Building footprints to walk around. Cells inside them, and yards without a way in, get the cost of
            the nearest reached cell plus the straight way from there. Without buildings the way off the street is
            straight.
        barriers: Areas nobody walks into, such as water or railway land. Bridges in the graph still cross them.
        off_network_distance: Largest distance from a reached street in metres, ``None`` for no limit.
        departure_time: Departure time on a graph with a timetable: ``"HH:MM"`` or a window ``(start, end)`` or
            ``(start, end, step_min)`` summarised by ``stat``. ``None`` uses the mean waits stored in the graph.
        stat: How the costs of a departure window are combined: ``"mean"``, ``"median"``, ``"min"``, ``"max"`` or a
            percentile as a number.
        max_transfers: Largest number of transfers between vehicles.
        min_transfer_min: Shortest time for a transfer, minutes.

    Returns:
        :class:`Raster` of the cost in the CRS of the graph, ``NaN`` where nothing is reached.

    Raises:
        ValueError: No street is reached within ``weight_value_cutoff``.

    Notes:
        Off the street people move at the median speed of the reached edges. A cell with two streets, for example an
        embankment under a bridge, has the lower cost of the two.

    Examples:
        >>> time = get_isochrone_raster(graph, origins=stop, weight_value_cutoff=15, buildings=buildings)
        >>> time.plot(cmap="viridis", interpolation="bilinear")
        >>> bands = get_isopolygons(time, step=5)
    """
    _check(weight_type, weight_value_cutoff, cell_size, off_network_distance)
    crs = urban_graph.nodes_gdf.crs
    origins, source_crs = routing_table(urban_graph, origins, "origins", graph_node_column, node_ids=origin_nodes)
    areas = _areas(mask, buildings, barriers, source_crs=source_crs, crs=crs)
    cost = multi_source_dijkstra(
        urban_graph,
        source_nodes=origin_nodes,
        gdf_sources=origins,
        graph_node_column=graph_node_column,
        weight=weight_type,
        cutoff=weight_value_cutoff,
        reverse=False,
        output="distances",
        **timetable_kwargs(
            departure_time=departure_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
        ),
    ).sparse.to_dense()
    return _surface(
        urban_graph,
        cost.astype(float).rename(weight_type),
        None,
        weight_value_cutoff=weight_value_cutoff,
        cell_size=cell_size,
        off_network_distance=off_network_distance,
        reverse=False,
        **areas,
    )[0]


def get_coverage_raster(
    urban_graph: UrbanGraph,
    *,
    destinations: pd.DataFrame | gpd.GeoSeries | None = None,
    destination_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    weight_value_cutoff: float | None = None,
    cell_size: float = 5.0,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    buildings: gpd.GeoDataFrame | None = None,
    barriers: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    off_network_distance: float | None = 150.0,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
) -> CoverageRaster:
    """
    Travel time or distance from every cell of a grid to its nearest destination, and which destination that is.

    The raster counterpart of :func:`get_graph_coverage` and :func:`get_stepped_graph_coverage`: a smooth cost instead
    of bands. Places between the streets are filled as in :func:`get_isochrone_raster`.

    Args:
        urban_graph: City graph with node and edge tables.
        destinations: Services the cost is measured to. Ids in ``graph_node_column`` are used if present, otherwise
            geometries are snapped to the nearest nodes. Pass either this or ``destination_nodes``.
        destination_nodes: Node ids of the destinations, used instead of ``destinations``.
        graph_node_column: Name of the column with node ids in ``destinations``.
        weight_type: ``"time_min"`` for minutes or ``"length_meter"`` for metres.
        weight_value_cutoff: Largest cost. ``None`` covers everything that can reach a destination.
        cell_size: Cell side in metres. Yards need 5 m or less, a whole city 10 to 20 m.
        mask: Area of the rasters. Without it the grid surrounds the reached streets.
        buildings: Building footprints to walk around, see :func:`get_isochrone_raster`.
        barriers: Areas nobody walks into, such as water or railway land. Bridges in the graph still cross them.
        off_network_distance: Largest distance from a reached street in metres, ``None`` for no limit.
        arrival_time: Arrival time on a graph with a timetable: ``"HH:MM"`` or a window ``(start, end)`` or
            ``(start, end, step_min)`` summarised by ``stat``. ``None`` uses the mean waits stored in the graph.
        stat: How the costs of an arrival window are combined: ``"mean"``, ``"median"``, ``"min"``, ``"max"`` or a
            percentile as a number.
        max_transfers: Largest number of transfers between vehicles.
        min_transfer_min: Shortest time for a transfer, minutes.

    Returns:
        :class:`CoverageRaster` with the rasters ``cost`` and ``zone`` in the CRS of the graph, ``NaN`` where no
        destination is reached. ``get_class_polygons(coverage.zone)`` turns the zones into polygons.

    Raises:
        ValueError: No street is reached within ``weight_value_cutoff``.

    Examples:
        >>> coverage = get_coverage_raster(graph, destinations=schools, weight_value_cutoff=15, buildings=buildings)
        >>> coverage.cost.plot(cmap="viridis", interpolation="bilinear")
    """
    _check(weight_type, weight_value_cutoff, cell_size, off_network_distance)
    crs = urban_graph.nodes_gdf.crs
    destinations, source_crs = routing_table(
        urban_graph, destinations, "destinations", graph_node_column, node_ids=destination_nodes
    )
    areas = _areas(mask, buildings, barriers, source_crs=source_crs, crs=crs)
    nearest = multi_source_dijkstra_nearest_source(
        urban_graph,
        source_nodes=destination_nodes,
        gdf_sources=destinations,
        graph_node_column=graph_node_column,
        weight=weight_type,
        cutoff=weight_value_cutoff,
        reverse=True,
        **timetable_kwargs(
            arrival_time=arrival_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
        ),
    )
    # destinations at one node share a zone, which is named after the first of them
    source_nodes = pd.Index(nearest.attrs["source_nodes"].to_numpy())
    first = ~source_nodes.duplicated()
    positions = np.append(np.flatnonzero(first), -1)
    zone = pd.Series(positions[source_nodes[first].get_indexer(nearest["source_node"])], index=nearest.index)
    return CoverageRaster(
        *_surface(
            urban_graph,
            nearest["dist"].sparse.to_dense().astype(float).rename(weight_type),
            zone,
            weight_value_cutoff=weight_value_cutoff,
            cell_size=cell_size,
            off_network_distance=off_network_distance,
            reverse=True,
            **areas,
        )
    )
