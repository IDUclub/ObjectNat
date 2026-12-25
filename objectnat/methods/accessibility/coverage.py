from typing import Any, Iterable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from iduedu import UrbanGraph, multi_source_dijkstra_nearest_source
from shapely import concave_hull, multipoints
from shapely.geometry.base import BaseGeometry

from objectnat.methods.accessibility._geometry import dissolve_cells
from objectnat.methods.accessibility._utils import (
    ReachedEdgeSpeeds,
    SteppedGeometryType,
    build_radius_clip_geometry,
    build_voronoi_cells,
    build_ways_clip_geometry,
    check_buffer_args,
    check_cutoff,
    node_points,
    routing_table,
    select_geometry_nodes,
    stepped_accessibility,
    timetable_kwargs,
)
from objectnat.methods.utils.inputs import legacy_arguments, read_area


@legacy_arguments(
    renamed={"gdf_destinations": "destinations", "zone": "mask"}, removed=("buffer_factor",), voronoi=True
)
def get_graph_coverage(
    urban_graph: UrbanGraph,
    *,
    destinations: pd.DataFrame | gpd.GeoSeries | None = None,
    destination_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    geometry_type: Literal["radius", "ways", "voronoi"] = "voronoi",
    weight_value_cutoff: float | None = None,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    road_buffer_size: float = 5.0,
    off_network_distance: float | None = 150.0,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Calculate coverage zones of destinations (services) on an urban graph using
    Dijkstra reachability and Voronoi partitioning.

    Coverage answers *"which area is served by each destination"*. The function:

    1. Snaps each destination to its nearest graph node (or uses the provided
       ``destination_nodes``).
    2. Runs a multi-source Dijkstra search on the reversed graph, so every
       reachable node is labelled with its nearest destination within
       ``weight_value_cutoff``.
    3. Builds Voronoi polygons around the graph nodes.
    4. Dissolves the reachable Voronoi cells per destination into one zone each.
    5. Clips the result to ``mask``, to a residual-radius / road geometry
       (``geometry_type``), or to the concave hull of the reachable nodes.

    Args:
        urban_graph:
            City graph with node (``nodes_gdf``) and edge (``edges_gdf``) tables.

        destinations (GeoDataFrame, GeoSeries or DataFrame, optional):
            Destinations the coverage is measured *to*. If the table already
            contains ``graph_node_column`` those node ids are used directly;
            otherwise each geometry is snapped to its nearest graph node. Pass
            either this or ``destination_nodes``.

        destination_nodes (Iterable, optional):
            Node ids of the destinations, used instead of ``destinations``.

        graph_node_column:
            Name of the column with graph node ids in ``destinations``.

        weight_type:
            Type of edge weight used for path calculation:

            - ``"time_min"``: edge travel time in minutes
            - ``"length_meter"``: edge length in metres

        geometry_type:
            Optional refinement of the coverage shape:

            - ``"voronoi"`` (default): Voronoi cells clipped to the mask or the concave hull
            - ``"radius"``: additionally clip to buffers around the reachable nodes
              (remaining budget as a distance, at most ``off_network_distance``)
            - ``"ways"``: additionally clip to buffered road geometry inside the
              residual radii (walk edges only on intermodal/walk graphs)

            Radius and ways require ``weight_value_cutoff``.

        weight_value_cutoff (float, optional):
            Maximum path cost, e.g. max travel time or distance. Units depend on
            ``weight_type``.

        mask (GeoDataFrame | GeoSeries | shapely geometry, optional):
            Boundary polygon to clip the resulting zones. Bare geometries use the CRS of destinations,
            or the graph CRS for node ids.

        road_buffer_size:
            Buffer applied to graph edges for ``geometry_type="ways"``, in metres
            (default 5.0).

        off_network_distance (float | None, optional):
            For ``geometry_type="radius"``: how far from the network, in metres, a place may lie and still count
            as reached. Every reachable node is buffered by its remaining budget converted to a distance, but by
            no more than this, so the area follows the network instead of growing into a straight-line circle
            around the start. ``None`` buffers by the whole remaining budget. Defaults to 150.
        arrival_time (str | tuple, optional):
            Arrival time at the destinations on a graph with a timetable (IduEdu 3.6+): ``"HH:MM"``, or a
            window ``(start, end)`` / ``(start, end, step_min)`` of arrivals summarised by ``stat``. Zones then
            show from where a destination is reached by that time. ``None`` (default) ignores the timetable
            and uses the mean waits stored in the graph.
        stat (str | float, optional):
            How the costs of an arrival window are combined: ``"mean"`` (IduEdu default), ``"median"``, ``"min"``,
            ``"max"`` or a percentile as a number, e.g. ``85`` for a cost met in 85% of the cases. Only used
            with a window.
        max_transfers (int, optional):
            Largest number of transfers between transit vehicles. ``None`` (default) sets no limit.
        min_transfer_min (float, optional):
            Shortest time for a transfer between vehicles, minutes. ``None`` (default) uses IduEdu's value.
        max_workers (int, optional):
            Number of workers for polygon construction. None uses all cores.

    Returns:
        gpd.GeoDataFrame:
            One coverage polygon per destination, returned in the CRS of
            ``destinations`` (or the graph CRS when node ids are passed). The
            index matches ``destinations`` / ``destination_nodes``.

    Notes:
        - For a directed graph the search runs on the reversed edges, so a zone
          describes the area from which its destination can be reached.
        - On walk and intermodal graphs the zones are built from nodes reachable on foot,
          so route nodes sharing a stop cannot give one place to several destinations.
        - An empty ``GeoDataFrame`` is returned when nothing is reachable.
    """

    if geometry_type not in {"radius", "ways", "voronoi"}:
        raise ValueError(f"Unsupported geometry_type={geometry_type!r}")
    if geometry_type != "voronoi" and weight_value_cutoff is None:
        raise ValueError("weight_value_cutoff is required for geometry_type='radius' or 'ways'")
    check_buffer_args(1.0, road_buffer_size, off_network_distance)
    check_cutoff(weight_value_cutoff)

    local_crs = urban_graph.nodes_gdf.crs
    destinations, original_crs = routing_table(
        urban_graph, destinations, "destinations", graph_node_column, node_ids=destination_nodes
    )
    mask_geom = read_area(mask, "mask", shapely_crs=original_crs, crs=local_crs) if mask is not None else None

    nearest_sources = multi_source_dijkstra_nearest_source(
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
    source_nodes_s = nearest_sources.attrs["source_nodes"]
    distances = nearest_sources["dist"].sparse.to_dense()
    reachable_mask = np.isfinite(distances)
    reachable_nodes = pd.DataFrame(
        {
            "node_to": nearest_sources.loc[reachable_mask, "source_node"],
            "dist": distances.loc[reachable_mask].astype(float),
        },
        index=pd.Index(nearest_sources.index[reachable_mask], name="node"),
    )

    if reachable_nodes.empty or weight_value_cutoff == 0:
        return gpd.GeoDataFrame(geometry=[], crs=original_crs, index=source_nodes_s.index[:0])
    reachable_graph_nodes_gdf = select_geometry_nodes(urban_graph, node_points(urban_graph, reachable_nodes))
    speed_m_per_min = (
        ReachedEdgeSpeeds(urban_graph).for_nodes(reachable_nodes.index)
        if geometry_type != "voronoi" and weight_type == "time_min"
        else None
    )

    if geometry_type == "radius":
        clip_zone = build_radius_clip_geometry(
            reachable_graph_nodes_gdf,
            weight_value=float(weight_value_cutoff),
            weight_type=weight_type,
            speed_m_per_min=speed_m_per_min,
            max_distance=off_network_distance,
            max_workers=max_workers,
        )
    elif geometry_type == "ways":
        clip_zone = build_ways_clip_geometry(
            urban_graph,
            reachable_graph_nodes_gdf,
            weight_value=float(weight_value_cutoff),
            weight_type=weight_type,
            speed_m_per_min=speed_m_per_min,
            road_buffer_size=float(road_buffer_size),
            max_workers=max_workers,
        )
    elif mask_geom is None:
        clip_zone = concave_hull(multipoints(reachable_graph_nodes_gdf.geometry.to_numpy()), ratio=0.5)
    else:
        clip_zone = mask_geom

    if geometry_type != "voronoi" and mask_geom is not None:
        clip_zone = clip_zone.intersection(mask_geom)

    if clip_zone.area == 0:
        return gpd.GeoDataFrame(geometry=[], crs=original_crs, index=source_nodes_s.index[:0])
    cells = build_voronoi_cells(
        urban_graph,
        reachable_graph_nodes_gdf,
        value_column="node_to",
        local_crs=local_crs,
        clip_geom=clip_zone if geometry_type != "voronoi" else None,
    )
    result = dissolve_cells(cells, "node_to", max_workers=max_workers)
    zone_coverages = result.clip(clip_zone, keep_geom_type=True)

    source_index_by_node = pd.DataFrame(
        {
            "node_to": source_nodes_s.to_numpy(),
            "__source_index": source_nodes_s.index,
        }
    )
    zone_coverages = zone_coverages.merge(source_index_by_node, on="node_to", how="inner")
    zone_coverages = zone_coverages.drop(columns="node_to").set_index("__source_index")
    zone_coverages.index.name = source_nodes_s.index.name

    return zone_coverages.to_crs(original_crs)


@legacy_arguments(renamed={"gdf_destinations": "destinations", "zone": "mask"}, voronoi=True)
def get_stepped_graph_coverage(
    urban_graph: UrbanGraph,
    *,
    destinations: pd.DataFrame | gpd.GeoSeries | None = None,
    destination_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    geometry_type: SteppedGeometryType = "voronoi",
    weight_value_cutoff: float | None = None,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    step: float | None = None,
    buffer_factor: float = 0.7,
    road_buffer_size: float = 5.0,
    off_network_distance: float | None = 150.0,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Calculate stepped coverage zones of destinations (services), combining graph
    reachability with banded (stepped) isochrone geometry.

    Like :func:`get_graph_coverage`, but instead of one zone per destination the
    reachable area is split into concentric bands of width ``step``. The
    function:

    1. Snaps each destination to its nearest graph node (or uses the provided
       ``destination_nodes``).
    2. Runs a multi-source Dijkstra search on the reversed graph, labelling
       every reachable node with the cost to its nearest destination.
    3. Buckets the nodes into steps and builds banded geometry with the
       selected ``geometry_type``.
    4. Optionally clips the bands to ``mask``.

    Args:
        urban_graph:
            City graph with node and edge tables.

        destinations (GeoDataFrame, GeoSeries or DataFrame, optional):
            Destinations the coverage is measured *to*. If the table contains
            ``graph_node_column`` those ids are used; otherwise geometries are
            snapped to nearest nodes. Pass either this or ``destination_nodes``.

        destination_nodes (Iterable, optional):
            Node ids of the destinations, used instead of ``destinations``.

        graph_node_column:
            Name of the graph node id column in ``destinations``.

        weight_type:
            Type of edge weight used for path calculation:

            - ``"time_min"``: edge travel time in minutes
            - ``"length_meter"``: edge length in metres

        geometry_type:
            Method used to build each step's geometry:

            - ``"voronoi"`` (default): Voronoi cells clipped to the mask or the convex hull
            - ``"radius"``: Voronoi cells clipped to the radius buffers (see ``off_network_distance``)
            - ``"ways"``: Voronoi cells clipped to buffered road geometry
              (walk edges only on intermodal/walk graphs)
            - ``"separate"``: independent circular buffers per step

        weight_value_cutoff (float, optional):
            Maximum path cost limiting the coverage extent. If ``None``, the
            farthest reachable node defines the extent.

        mask (GeoDataFrame | GeoSeries | shapely geometry, optional):
            Boundary polygon to clip the resulting stepped zones. Bare geometries use the CRS of destinations,
            or the graph CRS for node ids.

        step (float, optional):
            Width of each step, in units of ``weight_type``. Defaults to
            100 metres for ``length_meter`` and 1 minute for ``time_min``.

        buffer_factor:
            Buffer multiplier used by ``geometry_type="separate"`` (default 0.7).

        road_buffer_size:
            Edge buffer for ``geometry_type="ways"``, in metres (default 5.0).

        off_network_distance (float | None, optional):
            For ``geometry_type="radius"``: how far from the network, in metres, a place may lie and still count
            as reached. Every reachable node is buffered by its remaining budget converted to a distance, but by
            no more than this, so the area follows the network instead of growing into a straight-line circle
            around the start. ``None`` buffers by the whole remaining budget. Defaults to 150.
        arrival_time (str | tuple, optional):
            Arrival time at the destinations on a graph with a timetable (IduEdu 3.6+): ``"HH:MM"``, or a
            window ``(start, end)`` / ``(start, end, step_min)`` of arrivals summarised by ``stat``. Zones then
            show from where a destination is reached by that time. ``None`` (default) ignores the timetable
            and uses the mean waits stored in the graph.
        stat (str | float, optional):
            How the costs of an arrival window are combined: ``"mean"`` (IduEdu default), ``"median"``, ``"min"``,
            ``"max"`` or a percentile as a number, e.g. ``85`` for a cost met in 85% of the cases. Only used
            with a window.
        max_transfers (int, optional):
            Largest number of transfers between transit vehicles. ``None`` (default) sets no limit.
        min_transfer_min (float, optional):
            Shortest time for a transfer between vehicles, minutes. ``None`` (default) uses IduEdu's value.
        max_workers (int, optional):
            Number of workers for polygon construction. None uses all cores.

    Returns:
        gpd.GeoDataFrame:
            Stepped coverage polygons with a ``time_min`` or ``length_meter`` column (the upper bound of
            each step) and ``geometry``, returned in
            the CRS of ``destinations`` (or the graph CRS).

    Notes:
        - For a directed graph the search runs on the reversed edges; for an
          undirected graph on the original symmetric adjacency.
        - On walk and intermodal graphs the bands are built from nodes reachable on foot,
          so transit route nodes at a stop, whose cost includes the wait, do not move it to a later band.
        - An empty ``GeoDataFrame`` is returned when nothing is reachable.
    """

    return stepped_accessibility(
        urban_graph,
        source_nodes=destination_nodes,
        sources=destinations,
        graph_node_column=graph_node_column,
        weight_type=weight_type,
        weight_value_cutoff=weight_value_cutoff,
        step=step,
        geometry_type=geometry_type,
        mask=mask,
        buffer_factor=buffer_factor,
        road_buffer_size=road_buffer_size,
        off_network_distance=off_network_distance,
        timetable=timetable_kwargs(
            arrival_time=arrival_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
        ),
        reverse=True,
        max_workers=max_workers,
    )
