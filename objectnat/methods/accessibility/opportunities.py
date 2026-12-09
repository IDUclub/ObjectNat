from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from iduedu import UrbanGraph, single_source_dijkstra

from objectnat.methods.accessibility._utils import geometry_edges, timetable_kwargs


def _minutes(value) -> float:
    """``"HH:MM"`` (hours may pass 24) or a number of minutes after midnight."""
    if isinstance(value, str):
        hours, minutes = value.strip().split(":")[:2]
        return int(hours) * 60 + float(minutes)
    return float(value)


def _snap_nodes(urban_graph: UrbanGraph, points: gpd.GeoSeries) -> np.ndarray:
    """Nearest graph node of every point; on walk and intermodal graphs only nodes of walkable edges are used."""
    nodes = urban_graph.nodes_gdf
    edges = geometry_edges(urban_graph)
    candidates = nodes.loc[nodes.index.isin(edges["u"]) | nodes.index.isin(edges["v"])]
    if candidates.empty:
        candidates = nodes
    tree = shapely.STRtree(candidates.geometry.to_numpy())
    nearest = tree.nearest(points.to_crs(nodes.crs).to_numpy())
    return candidates.index.to_numpy()[nearest]


def _open_mask(opportunities: pd.DataFrame, opens_column, closes_column, arrival_time) -> np.ndarray:
    """Opportunities open at ``arrival_time`` (a time, or a whole ``(start, end[, step])`` window)."""
    if opens_column is None and closes_column is None:
        return np.ones(len(opportunities), dtype=bool)
    if arrival_time is None:
        raise ValueError("opens_column / closes_column need arrival_time")
    if isinstance(arrival_time, (tuple, list)):
        start, end = _minutes(arrival_time[0]), _minutes(arrival_time[1])
    else:
        start = end = _minutes(arrival_time)
    opens = (
        opportunities[opens_column].map(_minutes).to_numpy(float)
        if opens_column is not None
        else np.zeros(len(opportunities))
    )
    closes = (
        opportunities[closes_column].map(_minutes).to_numpy(float)
        if closes_column is not None
        else np.full(len(opportunities), 24 * 60.0)
    )
    closes = np.where(closes < opens, closes + 24 * 60, closes)  # open past midnight
    is_open = np.zeros(len(opportunities), dtype=bool)
    for shift in (0.0, 24 * 60.0):  # an arrival after midnight may fall into yesterday's opening hours
        is_open |= (opens <= start + shift) & (end + shift < closes)
    return is_open


def get_cumulative_opportunities(
    urban_graph: UrbanGraph,
    *,
    gdf_from: gpd.GeoDataFrame,
    gdf_opportunities: gpd.GeoDataFrame,
    weight_value_cutoff: float,
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    weight_column: str | None = None,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    opens_column: str | None = None,
    closes_column: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Count the opportunities (services, jobs, places) that can be reached from every object within a cost limit.

    This is the cumulative-opportunities measure of accessibility: for every object of ``gdf_from`` (buildings,
    grid cells, stops) it counts, or sums by ``weight_column``, the objects of ``gdf_opportunities`` reachable
    within ``weight_value_cutoff``. On a graph with a timetable the search can be tied to an arrival time
    (``arrival_time``), summarised over a window of arrivals (``stat``) and limited in transfers, and
    opportunities can be filtered by opening hours.

    Args:
        urban_graph (UrbanGraph):
            IduEdu graph to search on.
        gdf_from (gpd.GeoDataFrame):
            Objects to measure accessibility for. Each is attached to its nearest graph node; on walk and
            intermodal graphs only nodes of walkable edges are used.
        gdf_opportunities (gpd.GeoDataFrame):
            Opportunities to count, attached to the graph the same way.
        weight_value_cutoff (float):
            Largest cost to an opportunity that still counts, in units of ``weight_type``.
        weight_type (Literal["time_min", "length_meter"], optional):
            Cost of the edges: travel time in minutes (default) or length in metres.
        weight_column (str, optional):
            Column of ``gdf_opportunities`` summed instead of counting (capacity, jobs, floor area).
        arrival_time (str | tuple, optional):
            Arrival time at the opportunities on a graph with a timetable (IduEdu 3.6+): ``"HH:MM"``, or a
            window ``(start, end)`` / ``(start, end, step_min)`` summarised by ``stat``. ``None`` (default) uses
            the mean waits stored in the graph.
        stat (str | float, optional):
            How the costs of an arrival window are combined: ``"mean"``, ``"median"``, ``"min"``, ``"max"`` or a
            percentile as a number. Only used with a window.
        max_transfers (int, optional):
            Largest number of transfers between transit vehicles. ``None`` (default) sets no limit.
        min_transfer_min (float, optional):
            Shortest time for a transfer between vehicles, minutes. ``None`` (default) uses IduEdu's value.
        opens_column, closes_column (str, optional):
            Columns of ``gdf_opportunities`` with opening and closing times (``"HH:MM"`` or minutes after
            midnight; a closing time before the opening time means open past midnight). With them, only
            opportunities open at ``arrival_time``, or for the whole arrival window, are counted. Missing
            columns mean open from midnight or until the end of the day.

    Returns:
        gpd.GeoDataFrame:
            A copy of ``gdf_from`` with two columns: ``opportunities`` (the count, or the sum of
            ``weight_column``, of the opportunities within reach) and ``nearest`` (the cost to the nearest
            counted opportunity, NaN when none is within ``weight_value_cutoff``).

    Notes:
        - The search runs from the opportunities over the reversed graph, once per graph node that carries
          opportunities, so its time depends on the number of opportunity locations, not on ``gdf_from``.
        - On OSM graphs whose timetable is generated by IduEdu, use an arrival window: the trips of a single
          minute depend on the random phase of the generated schedule.
    """
    if weight_value_cutoff is None or weight_value_cutoff <= 0:
        raise ValueError(f"weight_value_cutoff must be > 0, got {weight_value_cutoff}")
    if weight_column is not None and weight_column not in gdf_opportunities.columns:
        raise ValueError(f"weight_column {weight_column!r} is not in gdf_opportunities")

    result = gdf_from.copy()
    result["opportunities"] = 0.0
    result["nearest"] = np.nan
    if gdf_from.empty or gdf_opportunities.empty:
        return result

    is_open = _open_mask(gdf_opportunities, opens_column, closes_column, arrival_time)
    opportunities = gdf_opportunities.loc[is_open]
    if opportunities.empty:
        return result
    weights = opportunities[weight_column].to_numpy(float) if weight_column is not None else np.ones(len(opportunities))
    by_node = pd.Series(weights).groupby(_snap_nodes(urban_graph, opportunities.geometry)).sum()

    from_nodes = _snap_nodes(urban_graph, gdf_from.geometry)
    total = np.zeros(len(gdf_from))
    nearest = np.full(len(gdf_from), np.inf)
    timetable = timetable_kwargs(
        arrival_time=arrival_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
    )
    for node, weight in by_node.items():
        costs = single_source_dijkstra(
            urban_graph,
            node,
            weight=weight_type,
            cutoff=weight_value_cutoff,
            reverse=True,
            output="distances",
            **timetable,
        )
        cost = costs.reindex(from_nodes).to_numpy(float)
        reached = np.isfinite(cost) & (cost <= weight_value_cutoff)
        total[reached] += weight
        nearest = np.where(reached, np.minimum(nearest, cost), nearest)

    result["opportunities"] = total
    result["nearest"] = np.where(np.isfinite(nearest), nearest, np.nan)
    return result
