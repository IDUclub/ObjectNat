from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain
from os import cpu_count
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from iduedu import UrbanGraph, single_source_dijkstra

from objectnat.methods.accessibility._utils import geometry_edges, snap_nodes, timetable_kwargs
from objectnat.methods.utils.inputs import check_positive, legacy_arguments, read_layer


def _minutes(value) -> float:
    """``"HH:MM"`` (hours may pass 24) or a number of minutes after midnight."""
    if isinstance(value, str):
        hours, minutes = value.strip().split(":")[:2]
        return int(hours) * 60 + float(minutes)
    return float(value)


def _walkable_nodes(urban_graph: UrbanGraph) -> gpd.GeoDataFrame:
    """Nodes of walkable edges on walk and intermodal graphs, all nodes on the others."""
    nodes = urban_graph.nodes_gdf
    edges = geometry_edges(urban_graph)
    candidates = nodes.loc[nodes.index.isin(edges["u"]) | nodes.index.isin(edges["v"])]
    return nodes if candidates.empty else candidates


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


@legacy_arguments(renamed={"gdf_from": "origins", "gdf_opportunities": "opportunities"})
def get_cumulative_opportunities(
    urban_graph: UrbanGraph,
    *,
    origins: gpd.GeoDataFrame | gpd.GeoSeries,
    opportunities: gpd.GeoDataFrame | gpd.GeoSeries,
    weight_value_cutoff: float,
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    weight_column: str | None = None,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    opens_column: str | None = None,
    closes_column: str | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Count the opportunities (services, jobs, places) that can be reached from every object within a cost limit.

    This is the cumulative-opportunities measure of accessibility: for every object of ``origins`` (buildings,
    grid cells, stops) it counts, or sums by ``weight_column``, the objects of ``opportunities`` reachable
    within ``weight_value_cutoff``. On a graph with a timetable the search can be tied to an arrival time
    (``arrival_time``), summarised over a window of arrivals (``stat``) and limited in transfers, and
    opportunities can be filtered by opening hours.

    Args:
        urban_graph (UrbanGraph):
            IduEdu graph to search on.
        origins (GeoDataFrame or GeoSeries):
            Objects to measure accessibility for. Each is attached to its nearest graph node; on walk and
            intermodal graphs only nodes of walkable edges are used.
        opportunities (GeoDataFrame or GeoSeries):
            Opportunities to count, attached to the graph the same way.
        weight_value_cutoff (float):
            Largest cost to an opportunity that still counts, in units of ``weight_type``.
        weight_type (Literal["time_min", "length_meter"], optional):
            Cost of the edges: travel time in minutes (default) or length in metres.
        weight_column (str, optional):
            Column of ``opportunities`` summed instead of counting (capacity, jobs, floor area).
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
            Columns of ``opportunities`` with opening and closing times (``"HH:MM"`` or minutes after
            midnight; a closing time before the opening time means open past midnight). With them, only
            opportunities open at ``arrival_time``, or for the whole arrival window, are counted. If either column is
            omitted, its default is midnight for opening and the end of the day for closing.

        max_workers (int, optional):
            Number of parallel searches. None uses all cores.

    Returns:
        gpd.GeoDataFrame:
            A copy of ``origins`` with two columns: ``opportunities`` (the count, or the sum of
            ``weight_column``, of the opportunities within reach) and ``nearest`` (the cost to the nearest
            counted opportunity, NaN when none is within ``weight_value_cutoff``).

    Notes:
        - The search runs from the opportunities over the reversed graph, once per graph node that carries
          opportunities, so its time depends on the number of opportunity locations, not on ``origins``.
        - On OSM graphs whose timetable is generated by IduEdu, use an arrival window: the trips of a single
          minute depend on the random phase of the generated schedule.
    """
    if weight_value_cutoff is None:
        raise ValueError(f"weight_value_cutoff must be > 0, got {weight_value_cutoff}")
    check_positive(weight_value_cutoff=weight_value_cutoff)
    origins = read_layer(origins, "origins")
    opportunities = read_layer(opportunities, "opportunities")
    for column in (weight_column, opens_column, closes_column):
        if column is not None and column not in opportunities:
            raise ValueError(f"opportunities have no column {column!r}")

    result = origins.copy()
    result["opportunities"] = 0.0
    result["nearest"] = np.nan
    if origins.empty or opportunities.empty:
        return result

    is_open = _open_mask(opportunities, opens_column, closes_column, arrival_time)
    opportunities = opportunities.loc[is_open]
    if opportunities.empty:
        return result
    weights = opportunities[weight_column].to_numpy(float) if weight_column is not None else np.ones(len(opportunities))
    candidates = _walkable_nodes(urban_graph)
    by_node = pd.Series(weights).groupby(snap_nodes(candidates, opportunities.geometry, "opportunities")).sum()
    from_nodes = snap_nodes(candidates, origins.geometry, "origins")
    total = np.zeros(len(origins))
    nearest = np.full(len(origins), np.inf)
    timetable = timetable_kwargs(
        arrival_time=arrival_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
    )
    search = partial(
        single_source_dijkstra,
        urban_graph,
        weight=weight_type,
        cutoff=weight_value_cutoff,
        reverse=True,
        output="distances",
        **timetable,
    )
    workers = max_workers if max_workers is not None else (cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # The first search prepares IduEdu's routing cache before the graph is shared by workers.
        for start in chain((0,), range(1, len(by_node), workers)):
            batch = by_node.iloc[start : start + (workers if start else 1)]
            for costs, weight in zip(pool.map(search, batch.index), batch):
                cost = costs.reindex(from_nodes).to_numpy(float)
                reached = np.isfinite(cost) & (cost <= weight_value_cutoff)
                total[reached] += weight
                nearest = np.where(reached, np.minimum(nearest, cost), nearest)

    result["opportunities"] = total
    result["nearest"] = np.where(np.isfinite(nearest), nearest, np.nan)
    return result
