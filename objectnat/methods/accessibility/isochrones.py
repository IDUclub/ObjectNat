from typing import Any, Iterable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from iduedu import UrbanGraph, dijkstra_parallel, single_source_dijkstra
from shapely.geometry import GeometryCollection
from shapely.geometry.base import BaseGeometry

from objectnat.methods.accessibility._geometry import buffer_unions
from objectnat.methods.accessibility._utils import (
    ReachedEdgeSpeeds,
    SteppedGeometryType,
    check_buffer_args,
    check_cutoff,
    node_points,
    radius_buffer_group,
    routing_table,
    select_geometry_nodes,
    separated_buffer_groups,
    stepped_accessibility,
    timetable_kwargs,
    ways_road_buffer_group,
)
from objectnat.methods.utils.inputs import legacy_arguments, read_area


def _reachable_per_origin(
    urban_graph: UrbanGraph,
    *,
    origin_nodes,
    origins,
    graph_node_column: str,
    weight_type: str,
    cutoff: float,
    max_workers: int | None,
    timetable: dict,
):
    """
    Origins resolved to graph nodes, and for each origin the costs of the nodes it reaches.

    Uses one single-source search per origin: IduEdu's batch call returns an origins x nodes sparse frame whose
    rows take longer to read back than the searches themselves. Falls back to the batch call if IduEdu's node
    resolution helper is not available.
    """
    try:
        from iduedu.graph.graph_inputs import (  # pylint: disable=import-outside-toplevel
            resolve_graph_nodes_input,
        )
    except ImportError:  # pragma: no cover - older/newer IduEdu layouts
        path_lengths = dijkstra_parallel(
            urban_graph,
            source_nodes=origin_nodes,
            gdf_sources=origins,
            graph_node_column=graph_node_column,
            weight=weight_type,
            cutoff=cutoff,
            max_workers=max_workers,
            output="distances",
            **timetable,
        )
        rows = ((index, row[row < np.inf]) for index, row in path_lengths.iterrows())
        return path_lengths.attrs["source_nodes"], rows

    origin_nodes_s = resolve_graph_nodes_input(
        urban_graph=urban_graph,
        nodes=origin_nodes,
        gdf=origins,
        graph_node_column=graph_node_column,
        nodes_name="origin_nodes",
        gdf_name="origins",
    )
    rows = (
        (
            index,
            single_source_dijkstra(
                urban_graph, node, weight=weight_type, cutoff=cutoff, output="distances", **timetable
            ),
        )
        for index, node in origin_nodes_s.items()
    )
    return origin_nodes_s, rows


@legacy_arguments(renamed={"gdf_origins": "origins", "zone": "mask"})
def get_graph_isochrones(
    urban_graph: UrbanGraph,
    *,
    weight_value_cutoff: float,
    origins: pd.DataFrame | gpd.GeoSeries | None = None,
    origin_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    geometry_type: Literal["radius", "ways", "separate"] = "radius",
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    buffer_factor: float = 0.7,
    road_buffer_size: float = 5.0,
    off_network_distance: float | None = 150.0,
    max_workers: int | None = None,
    departure_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
) -> gpd.GeoDataFrame:
    """
    Calculate accessibility isochrones from origin objects over an urban graph.

    An isochrone is the area reachable from an origin within ``weight_value_cutoff``.
    Unlike coverage, each origin gets its own independent isochrone, but all
    shortest-path searches run in a single parallel Numba call. The function:

    1. Snaps each origin to its nearest graph node (or uses the provided
       ``origin_nodes``).
    2. Runs one Dijkstra search per origin in parallel.
    3. Builds a reachability polygon for each origin with the selected
       ``geometry_type``.
    4. Optionally clips each isochrone to ``mask``.

    Args:
        urban_graph:
            City graph with node and edge tables.

        weight_value_cutoff (float):
            Maximum travel time (minutes) or distance (metres) defining the
            isochrone extent.

        origins (GeoDataFrame, GeoSeries or DataFrame, optional):
            Origin objects. If the table contains ``graph_node_column`` those ids
            are used; otherwise geometries are snapped to nearest nodes. Pass
            either this or ``origin_nodes``.

        origin_nodes (Iterable, optional):
            Ready-made origin node ids, used instead of ``origins``.

        graph_node_column:
            Name of the graph node id column in ``origins``.

        weight_type:
            Type of edge weight used for path calculation:

            - ``"time_min"``: time-based accessibility in minutes
            - ``"length_meter"``: distance-based accessibility in metres

        geometry_type:
            Method used to build each isochrone:

            - ``"radius"``: union of buffers around the reachable nodes by their remaining budget as a
              distance, at most ``off_network_distance``
            - ``"ways"``: buffered reachable road geometry (walk edges only on
              intermodal/walk graphs)
            - ``"separate"``: buffers of ``buffer_factor`` × residual distance around the reachable nodes,
              merged into one polygon

        mask (GeoDataFrame | GeoSeries | shapely geometry, optional):
            Boundary polygon to clip the resulting isochrones. Bare geometries use the CRS of origins,
            or the graph CRS for node ids.

        buffer_factor:
            Buffer multiplier used by ``geometry_type="separate"`` (default 0.7).

        road_buffer_size:
            Edge buffer for ``geometry_type="ways"``, in metres (default 5.0).

        off_network_distance (float | None, optional):
            For ``geometry_type="radius"``: how far from the network, in metres, a place may lie and still count
            as reached. Every reachable node is buffered by its remaining budget converted to a distance, but by
            no more than this, so the area follows the network instead of growing into a straight-line circle
            around the start. ``None`` buffers by the whole remaining budget. Defaults to 150.

        max_workers (int, optional):
            Number of workers for polygon construction and batched routing. None uses all cores.
        departure_time (str | tuple, optional):
            Departure time on a graph with a timetable (IduEdu 3.6+): ``"HH:MM"``, or a window
            ``(start, end)`` / ``(start, end, step_min)`` of departures summarised by ``stat``.
            ``None`` (default) ignores the timetable and uses the mean waits stored in the graph.
        stat (str | float, optional):
            How the costs of a departure window are combined: ``"mean"`` (IduEdu default), ``"median"``, ``"min"``,
            ``"max"`` or a percentile as a number, e.g. ``85`` for a cost met in 85% of the cases. Only used
            with a window.
        max_transfers (int, optional):
            Largest number of transfers between transit vehicles. ``None`` (default) sets no limit.
        min_transfer_min (float, optional):
            Shortest time for a transfer between vehicles, minutes. ``None`` (default) uses IduEdu's value.

    Returns:
        gpd.GeoDataFrame:
            One isochrone polygon per origin with a ``source_node`` column and
            ``geometry``, returned in the CRS of ``origins`` (or the graph
            CRS). The index matches ``origins`` / ``origin_nodes``.

    Notes:
        - For ``geometry_type="ways"`` the search budget is slightly extended so
          road edges are not clipped short of the boundary.
        - Origins with no reachable nodes are dropped from the result.
        - On walk and intermodal graphs the geometry is built from nodes reachable on
          foot; transit route nodes, whose distance includes the wait to board, only
          take part in the search.
    """

    if geometry_type not in {"radius", "ways", "separate"}:
        raise ValueError(f"Unsupported geometry_type={geometry_type!r}")
    check_cutoff(weight_value_cutoff)
    check_buffer_args(buffer_factor, road_buffer_size, off_network_distance)
    local_crs = urban_graph.nodes_gdf.crs
    origins, original_crs = routing_table(urban_graph, origins, "origins", graph_node_column, node_ids=origin_nodes)
    mask_geom = read_area(mask, "mask", shapely_crs=original_crs, crs=local_crs) if mask is not None else None

    calculation_cutoff = float(weight_value_cutoff)
    if geometry_type == "ways":
        calculation_cutoff += 100.0 if weight_type == "length_meter" else 1.0

    origin_nodes_s, reachable_per_origin = _reachable_per_origin(
        urban_graph,
        origin_nodes=origin_nodes,
        origins=origins,
        graph_node_column=graph_node_column,
        weight_type=weight_type,
        cutoff=calculation_cutoff,
        max_workers=max_workers,
        timetable=timetable_kwargs(
            departure_time=departure_time,
            stat=stat,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        ),
    )

    if weight_value_cutoff == 0:
        return gpd.GeoDataFrame({"source_node": []}, geometry=[], crs=original_crs, index=origin_nodes_s.index[:0])

    edge_speeds = ReachedEdgeSpeeds(urban_graph) if weight_type == "time_min" else None
    source_nodes = origin_nodes_s.to_numpy()

    prepared = []
    groups = []
    road_masks = {}
    for row_i, (source_index, distances) in enumerate(reachable_per_origin):
        distances = distances[np.isfinite(distances.to_numpy(dtype=float))]
        if distances.empty:
            continue
        speed_m_per_min = edge_speeds.for_nodes(distances.index) if edge_speeds is not None else None
        reachable = pd.DataFrame(
            {"dist": distances.to_numpy(dtype=float)}, index=pd.Index(distances.index, name="node")
        )
        reachable_graph_nodes_gdf = select_geometry_nodes(urban_graph, node_points(urban_graph, reachable))
        first_group = len(groups)
        if geometry_type in ("radius", "ways"):
            groups.append(
                radius_buffer_group(
                    reachable_graph_nodes_gdf,
                    weight_value=float(weight_value_cutoff),
                    weight_type=weight_type,
                    speed_m_per_min=speed_m_per_min,
                    # "ways" clips whole streets with these buffers, so they keep the full budget
                    max_distance=off_network_distance if geometry_type == "radius" else None,
                )
            )
        if geometry_type == "ways":
            road_masks[len(groups)] = first_group, reachable_graph_nodes_gdf.geometry.to_numpy()
            groups.append(ways_road_buffer_group(urban_graph, reachable_graph_nodes_gdf, float(road_buffer_size)))
        if geometry_type == "separate":
            # An unstepped isochrone has a single band, so there is no overlap to assign between bands.
            _, buffers = separated_buffer_groups(
                reachable_graph_nodes_gdf,
                weight_value=float(weight_value_cutoff),
                weight_type=weight_type,
                step=float(weight_value_cutoff) if weight_value_cutoff > 0 else 1.0,
                speed_m_per_min=speed_m_per_min,
                buffer_ratio=float(buffer_factor),
            )
            groups.extend(buffers)
        group_index = len(groups) - 1 if len(groups) > first_group else None
        prepared.append((source_index, source_nodes[row_i], group_index))

    merged = buffer_unions(groups, road_masks=road_masks, max_workers=max_workers)
    geometries = []
    result_index = []
    result_source_nodes = []
    for source_index, source_node, group_index in prepared:
        geom = merged[group_index] if group_index is not None else GeometryCollection()
        if mask_geom is not None:
            geom = geom.intersection(mask_geom)
        geometries.append(geom)
        result_index.append(source_index)
        result_source_nodes.append(source_node)

    result = gpd.GeoDataFrame(
        {"source_node": result_source_nodes},
        geometry=geometries,
        index=pd.Index(result_index, name=origin_nodes_s.index.name),
        crs=local_crs,
    )
    result = result[result.geometry.notna() & ~result.geometry.is_empty]
    return result.to_crs(original_crs)


@legacy_arguments(renamed={"gdf_origins": "origins", "zone": "mask"}, voronoi=True)
def get_stepped_graph_isochrones(
    urban_graph: UrbanGraph,
    *,
    origins: pd.DataFrame | gpd.GeoSeries | None = None,
    origin_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    geometry_type: SteppedGeometryType = "radius",
    weight_value_cutoff: float | None = None,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    step: float | None = None,
    buffer_factor: float = 0.7,
    road_buffer_size: float = 5.0,
    off_network_distance: float | None = 150.0,
    departure_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Calculate stepped accessibility isochrones from origin objects over an urban
    graph, splitting each reachable area into concentric bands of width ``step``.

    Unlike coverage, the search runs outward from the origins (along the original
    edge direction on a directed graph). The function:

    1. Snaps each origin to its nearest graph node (or uses the provided
       ``origin_nodes``).
    2. Runs a multi-source Dijkstra search outward from the origins.
    3. Buckets reachable nodes into steps and builds banded geometry with the
       selected ``geometry_type``.
    4. Optionally clips the bands to ``mask``.

    Args:
        urban_graph:
            City graph with node and edge tables.

        origins (GeoDataFrame, GeoSeries or DataFrame, optional):
            Origin objects. If the table contains ``graph_node_column`` those ids
            are used; otherwise geometries are snapped to nearest nodes. Pass
            either this or ``origin_nodes``.

        origin_nodes (Iterable, optional):
            Ready-made origin node ids, used instead of ``origins``.

        graph_node_column:
            Name of the graph node id column in ``origins``.

        weight_type:
            Type of edge weight used for path calculation:

            - ``"time_min"``: time-based accessibility in minutes
            - ``"length_meter"``: distance-based accessibility in metres

        geometry_type:
            Method used to build each step's geometry:

            - ``"voronoi"``: Voronoi cells clipped to the mask or the convex hull
            - ``"radius"`` (default): Voronoi cells clipped to the radius buffers (see ``off_network_distance``)
            - ``"ways"``: Voronoi cells clipped to buffered road geometry
              (walk edges only on intermodal/walk graphs)
            - ``"separate"``: independent circular buffers per step

        weight_value_cutoff (float, optional):
            Maximum travel time or distance. If ``None``, the isochrone is built
            out to the farthest reachable node.

        mask (GeoDataFrame | GeoSeries | shapely geometry, optional):
            Boundary polygon to clip the resulting stepped isochrones. Bare geometries use the CRS of origins,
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
        departure_time (str | tuple, optional):
            Departure time on a graph with a timetable (IduEdu 3.6+): ``"HH:MM"``, or a window
            ``(start, end)`` / ``(start, end, step_min)`` of departures summarised by ``stat``.
            ``None`` (default) ignores the timetable and uses the mean waits stored in the graph.
        stat (str | float, optional):
            How the costs of a departure window are combined: ``"mean"`` (IduEdu default), ``"median"``, ``"min"``,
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
            Stepped isochrone polygons with a ``time_min`` or ``length_meter`` column (the upper bound of
            each step) and ``geometry``, returned in
            the CRS of ``origins`` (or the graph CRS).

    Notes:
        - Multiple origins are processed together: the bands describe the
          combined reachability of all origins (each node keeps the distance to
          its nearest origin).
        - On walk and intermodal graphs the bands are built from nodes reachable on
          foot, so a stop is drawn in the band it is walked to, not in the bands of the
          waits for the vehicles that call there.
        - An empty ``GeoDataFrame`` is returned when nothing is reachable.
    """

    return stepped_accessibility(
        urban_graph,
        source_nodes=origin_nodes,
        sources=origins,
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
            departure_time=departure_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
        ),
        reverse=False,
        max_workers=max_workers,
    )
