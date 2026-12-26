from typing import Any, Iterable, Literal

import geopandas as gpd
import pandas as pd
from iduedu import UrbanGraph
from shapely.geometry.base import BaseGeometry

from objectnat.methods.accessibility.isochrones import get_graph_isochrones
from objectnat.methods.accessibility.opportunities import _minutes
from objectnat.methods.utils.inputs import legacy_arguments


def _clock(minutes: float) -> str:
    """Minutes after midnight as ``"HH:MM"``; hours may pass 24 for a service day running past midnight."""
    minutes = int(round(minutes))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


@legacy_arguments(renamed={"gdf_origins": "origins", "zone": "mask"})
def get_isochrone_profile(
    urban_graph: UrbanGraph,
    *,
    departure_times: Iterable[Any],
    weight_value_cutoff: float,
    origins: pd.DataFrame | gpd.GeoSeries | None = None,
    origin_nodes: Iterable[Any] | None = None,
    window_min: float | None = 30.0,
    stat: Literal["mean", "median", "min", "max"] | float | None = "median",
    graph_node_column: str = "graph_node_id",
    geometry_type: Literal["radius", "ways", "separate"] = "radius",
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    buffer_factor: float = 0.7,
    road_buffer_size: float = 5.0,
    off_network_distance: float | None = 150.0,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Isochrones of the same origins for a series of departure times on a graph with a timetable.

    Shows how the reach of a place changes over the day: one isochrone per origin and departure time, with its
    area, so the rows can be mapped one by one or plotted as a daily profile.

    Args:
        urban_graph (UrbanGraph):
            IduEdu graph with a timetable (IduEdu 3.6+, for example from ``iduedu.generate_timetable`` or GTFS).
        departure_times (Iterable):
            Departure times, ``"HH:MM"`` strings or minutes after midnight, for example
            ``[f"{h:02d}:00" for h in range(6, 24)]``.
        weight_value_cutoff (float):
            Travel time limit of every isochrone, minutes.
        origins (GeoDataFrame, GeoSeries or DataFrame, optional):
            Origins as geometries or a table with a graph node column. Alternative to ``origin_nodes``.
        origin_nodes (Iterable, optional):
            Origin graph node ids; alternative to ``origins``.
        window_min (float, optional):
            Width of the departure window that starts at each departure time, minutes (default 30). The costs
            of the departures in the window are combined by ``stat``, which suits generated timetables whose
            single trips depend on a random phase. ``None`` uses the exact departure time.
        stat (str | float, optional):
            How the costs of a window are combined: ``"median"`` (default), ``"mean"``, ``"min"``, ``"max"``
            or a percentile as a number. The cutoff applies to the combined cost.
        graph_node_column, geometry_type, mask, buffer_factor, road_buffer_size, off_network_distance, max_workers:
            As in :func:`get_graph_isochrones`.
        max_transfers (int, optional):
            Largest number of transfers between transit vehicles. ``None`` (default) sets no limit.
        min_transfer_min (float, optional):
            Shortest time for a transfer between vehicles, minutes. ``None`` (default) uses IduEdu's value.

    Returns:
        gpd.GeoDataFrame:
            The isochrones of :func:`get_graph_isochrones` for every departure time, with the columns
            ``departure_time`` (``"HH:MM"``) and ``area`` (square metres, in the graph CRS).
    """
    times = [_minutes(time) for time in departure_times]
    if not times:
        raise ValueError("departure_times is empty")
    if window_min is not None and window_min <= 0:
        raise ValueError(f"window_min must be > 0, got {window_min}")

    frames = []
    for start in times:
        departure = _clock(start) if window_min is None else (_clock(start), _clock(start + window_min))
        isochrones = get_graph_isochrones(
            urban_graph,
            weight_value_cutoff=weight_value_cutoff,
            origins=origins,
            origin_nodes=origin_nodes,
            graph_node_column=graph_node_column,
            geometry_type=geometry_type,
            mask=mask,
            buffer_factor=buffer_factor,
            road_buffer_size=road_buffer_size,
            off_network_distance=off_network_distance,
            max_workers=max_workers,
            departure_time=departure,
            stat=stat if window_min is not None else None,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        )
        isochrones["departure_time"] = _clock(start)
        isochrones["area"] = isochrones.to_crs(urban_graph.nodes_gdf.crs).area
        frames.append(isochrones)
    return gpd.GeoDataFrame(pd.concat(frames), crs=frames[0].crs)
