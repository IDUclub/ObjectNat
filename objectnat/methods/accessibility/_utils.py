from functools import cached_property
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from iduedu import UrbanGraph, multi_source_dijkstra
from shapely import convex_hull
from shapely.errors import GEOSException

from objectnat import config
from objectnat.methods.accessibility._geometry import BufferGroup, buffer_unions, dissolve_cells, point_buffer_group
from objectnat.methods.utils.geom_utils import overlay_by_value
from objectnat.methods.utils.inputs import is_metric, read_area, read_layer

SteppedGeometryType = Literal["radius", "ways", "separate", "voronoi"]
_WALK_ONLY_GRAPH_TYPES = {"intermodal", "walk"}


def snap_nodes(nodes: gpd.GeoDataFrame, geometry: gpd.GeoSeries, name: str) -> np.ndarray:
    """Match representative points to nodes and report distant matches in metres."""
    if nodes.empty:
        raise ValueError("urban_graph has no nodes")
    points = geometry.to_crs(nodes.crs).representative_point()
    matches = nodes.sindex.nearest(points.array, return_all=False)
    positions = matches[1][np.argsort(matches[0], kind="stable")]
    matched = nodes.geometry.iloc[positions]
    if is_metric(nodes.crs):
        distances = shapely.distance(points.array, matched.array)
    else:
        points, matched = points.to_crs(4326), matched.to_crs(4326)
        _, _, distances = points.crs.get_geod().inv(
            points.x.to_numpy(), points.y.to_numpy(), matched.x.to_numpy(), matched.y.to_numpy()
        )
    far = distances > 500
    if far.any():
        config.logger.warning(
            f"{name}: {far.sum()} objects are farther than 500 m from the nearest node "
            f"(largest distance: {distances.max():.0f} m)"
        )
    return nodes.index.to_numpy()[positions]


def routing_table(urban_graph, table, name, graph_node_column, *, node_ids=None):
    """Validate a source table and resolve implicit nodes while keeping the input index."""
    crs = urban_graph.nodes_gdf.crs
    if table is None:
        return None, crs
    if node_ids is not None:
        raise ValueError(f"Pass either {name.removesuffix('s')}_nodes or {name}, not both")
    if isinstance(table, gpd.GeoSeries):
        table = table.to_frame("geometry")
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{name} must be a GeoDataFrame, GeoSeries or DataFrame")
    if table.empty:
        raise ValueError(f"{name} must not be empty")
    if table.index.has_duplicates:
        raise ValueError(f"{name}.index must be unique")
    if isinstance(table, gpd.GeoDataFrame):
        if graph_node_column not in table:
            table = read_layer(table, name)
            if table.empty:
                raise ValueError(f"{name} has no usable geometries")
            nodes = snap_nodes(urban_graph.nodes_gdf, table.geometry, name)
            table = table[["geometry"]].assign(**{graph_node_column: nodes})
        crs = table.crs or crs
    if graph_node_column not in table:
        raise ValueError(f"{name} has no node column {graph_node_column!r}")
    if not table[graph_node_column].isin(urban_graph.nodes_gdf.index).all():
        raise ValueError(f"{name}[{graph_node_column!r}] contains missing or unknown graph nodes")
    return table, crs


def check_cutoff(weight_value_cutoff):
    """Check an optional travel cost limit."""
    if weight_value_cutoff is not None and not weight_value_cutoff >= 0:
        raise ValueError(f"weight_value_cutoff must be >= 0, got {weight_value_cutoff}")


def check_buffer_args(buffer_factor: float, road_buffer_size: float, off_network_distance: float | None = None) -> None:
    """Validate the buffer arguments shared by the accessibility functions."""
    if buffer_factor <= 0:
        raise ValueError(f"buffer_factor must be > 0, got {buffer_factor}")
    if road_buffer_size <= 0:
        raise ValueError(f"road_buffer_size must be > 0, got {road_buffer_size}")
    if off_network_distance is not None and not off_network_distance > 0:
        raise ValueError(f"off_network_distance must be > 0 or None, got {off_network_distance}")


def node_points(urban_graph: UrbanGraph, table: pd.DataFrame) -> gpd.GeoDataFrame:
    """Graph node points for the rows of ``table`` (indexed by node id), with its columns."""
    return urban_graph.nodes_gdf.loc[pd.Index(table.index), ["geometry"]].join(table, how="left")


def timetable_kwargs(
    *,
    departure_time=None,
    arrival_time=None,
    stat=None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
) -> dict:
    """
    Timetable options for IduEdu searches, only those that are set.

    Empty when none are set, so a search runs exactly as on a graph without a timetable.
    """
    options = {
        "departure_time": departure_time,
        "arrival_time": arrival_time,
        "stat": stat,
        "max_transfers": max_transfers,
        "min_transfer_min": min_transfer_min,
    }
    return {name: value for name, value in options.items() if value is not None}


def stepped_accessibility(
    urban_graph: UrbanGraph,
    *,
    source_nodes,
    sources,
    graph_node_column: str,
    weight_type: str,
    weight_value_cutoff: float | None,
    step: float | None,
    geometry_type: SteppedGeometryType,
    mask,
    buffer_factor: float,
    road_buffer_size: float,
    off_network_distance: float | None,
    reverse: bool,
    timetable: dict | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """
    Bands of width ``step`` of the cost to the nearest source: stepped isochrones search from the origins
    (``reverse=False``), stepped coverage towards the services (``reverse=True``).
    """
    if geometry_type not in {"radius", "ways", "separate", "voronoi"}:
        raise ValueError(f"Unsupported geometry_type={geometry_type!r}")
    if step is None:
        step = 100.0 if weight_type == "length_meter" else 1.0
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    check_buffer_args(buffer_factor, road_buffer_size, off_network_distance)

    check_cutoff(weight_value_cutoff)
    name = "destinations" if reverse else "origins"
    sources, original_crs = routing_table(urban_graph, sources, name, graph_node_column, node_ids=source_nodes)
    local_crs = urban_graph.nodes_gdf.crs
    mask_geom = read_area(mask, "mask", shapely_crs=original_crs, crs=local_crs) if mask is not None else None
    distances = multi_source_dijkstra(
        urban_graph,
        source_nodes=source_nodes,
        gdf_sources=sources,
        graph_node_column=graph_node_column,
        weight=weight_type,
        cutoff=weight_value_cutoff,
        reverse=reverse,
        output="distances",
        **(timetable or {}),
    ).sparse.to_dense()
    reachable = np.isfinite(distances)
    reachable_nodes = pd.DataFrame(
        {"dist": distances[reachable].astype(float)}, index=pd.Index(distances.index[reachable], name="node")
    )
    if reachable_nodes.empty or weight_value_cutoff == 0:
        return gpd.GeoDataFrame({weight_type: []}, geometry=[], crs=original_crs)

    weight_value = float(reachable_nodes["dist"].max()) if weight_value_cutoff is None else float(weight_value_cutoff)
    result = build_stepped_accessibility_geometry(
        urban_graph,
        node_points(urban_graph, reachable_nodes),
        geometry_type=geometry_type,
        weight_value=weight_value,
        weight_type=weight_type,
        step=float(step),
        local_crs=local_crs,
        mask=mask_geom,
        buffer_factor=float(buffer_factor),
        road_buffer_size=float(road_buffer_size),
        off_network_distance=off_network_distance,
        max_workers=max_workers,
    )
    return result.rename(columns={"dist": weight_type}).to_crs(original_crs)


def geometry_edges(urban_graph: UrbanGraph) -> gpd.GeoDataFrame:
    """Return the edges that shape accessibility geometry.

    Walk and intermodal graphs use their pedestrian (``type == "walk"``) edges; other
    graphs, or graphs without a ``type`` column, use every edge.
    """
    mask = _geometry_edge_mask(urban_graph)
    edges = urban_graph.edges_gdf
    return edges if mask is None else edges.loc[mask]


def _geometry_edge_mask(urban_graph: UrbanGraph) -> np.ndarray | None:
    edges = urban_graph.edges_gdf
    if urban_graph.type in _WALK_ONLY_GRAPH_TYPES and "type" in edges.columns:
        walk = edges["type"].eq("walk").to_numpy(dtype=bool, na_value=False)
        if walk.any():
            return walk
    return None


def select_geometry_nodes(urban_graph: UrbanGraph, reachable_graph_nodes_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep the reachable nodes that shape geometry, one per location.

    Only endpoints of :func:`geometry_edges` are kept, unless none of them is reachable,
    and nodes sharing a location are collapsed onto the smallest ``dist``. Several route
    nodes can sit on one stop; a Voronoi cell shared by them would otherwise be assigned
    to every band they fall in.
    """
    edges = geometry_edges(urban_graph)
    nodes = reachable_graph_nodes_gdf
    on_geometry_edges = nodes.index.isin(edges["u"]) | nodes.index.isin(edges["v"])
    if on_geometry_edges.any():
        nodes = nodes.loc[on_geometry_edges]
    ordered = nodes.iloc[np.argsort(nodes["dist"].to_numpy(dtype=float), kind="stable")]
    location = pd.MultiIndex.from_arrays([ordered.geometry.x.to_numpy(), ordered.geometry.y.to_numpy()])
    return ordered.iloc[np.flatnonzero(~location.duplicated())]


def _ordered_voronoi_cells(sites: gpd.GeoSeries, reachable: gpd.GeoSeries) -> np.ndarray | None:
    if shapely.geos_version < (3, 12, 0):
        return None

    # GEOS requires unique sites for ordered output. Map all nodes sharing
    # a location to that location's first occurrence.
    positions = sites.index.get_indexer(reachable.index)
    if np.any(positions < 0):
        return None
    points = sites.to_numpy()
    coordinates = shapely.get_coordinates(points)
    if len(coordinates) != len(points) or not np.isfinite(coordinates).all():
        return None
    location = pd.DataFrame(coordinates).groupby([0, 1], sort=False).ngroup().to_numpy()
    first = np.unique(location, return_index=True)[1]
    if len(first) < 2:
        return None
    try:
        diagram = shapely.voronoi_polygons(shapely.geometrycollections(points[first]), ordered=True)
    except (GEOSException, TypeError):
        return None
    cells = shapely.get_parts(diagram)
    if len(cells) != len(first):
        return None
    assigned = cells[location[positions]]
    # An interior site intersects only its own cell. On a border the spatial
    # join may assign several cells, so keep that path for such diagrams.
    reachable_xy = shapely.get_coordinates(reachable.to_numpy())
    if len(reachable_xy) != len(assigned) or not shapely.contains_xy(assigned, reachable_xy).all():
        return None
    return assigned


def build_voronoi_cells(
    urban_graph: UrbanGraph,
    reachable_graph_nodes_gdf: gpd.GeoDataFrame,
    *,
    value_column: str,
    local_crs: Any,
    clip_geom=None,
) -> gpd.GeoDataFrame:
    reachable_node_index = pd.Index(reachable_graph_nodes_gdf.index)
    edges = geometry_edges(urban_graph)
    if clip_geom is None:
        edges_near_reachable = edges[edges["u"].isin(reachable_node_index) | edges["v"].isin(reachable_node_index)]
        neighbor_nodes = pd.Index(edges_near_reachable["u"]).append(pd.Index(edges_near_reachable["v"])).unique()
        boundary_nodes = neighbor_nodes.difference(reachable_node_index)
        voronoi_node_index = reachable_node_index.append(boundary_nodes).unique()
    else:
        nodes = urban_graph.nodes_gdf
        on_edges = nodes.index.isin(edges["u"]) | nodes.index.isin(edges["v"])
        sites = nodes.geometry.loc[on_edges]
        shapely.prepare(clip_geom)
        inside = shapely.intersects_xy(clip_geom, sites.x.to_numpy(), sites.y.to_numpy())
        voronoi_node_index = sites.index[inside].append(reachable_node_index).unique()
    sites = urban_graph.nodes_gdf.geometry.loc[voronoi_node_index]
    assigned = _ordered_voronoi_cells(sites, reachable_graph_nodes_gdf.geometry)
    if assigned is not None:
        return gpd.GeoDataFrame(
            reachable_graph_nodes_gdf.reset_index(names="node")[["node", value_column]],
            geometry=assigned,
            crs=local_crs,
        )
    voronois = gpd.GeoDataFrame(geometry=list(sites.voronoi_polygons()), crs=local_crs)
    reachable_cell_index = reachable_graph_nodes_gdf.reset_index(names="node").sjoin(voronois, how="inner")
    return gpd.GeoDataFrame(
        reachable_cell_index[["node", value_column]].reset_index(drop=True),
        geometry=voronois.geometry.iloc[reachable_cell_index["index_right"].to_numpy()].reset_index(drop=True),
        crs=local_crs,
    )


def _edge_speeds(edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    speeds = (edges["length_meter"] / edges["time_min"]).to_numpy(na_value=np.nan)
    return speeds, np.isfinite(speeds) & (speeds > 0)


def edge_speed_m_per_min(urban_graph: UrbanGraph) -> float:
    speeds, usable = _edge_speeds(urban_graph.edges_gdf)
    if not usable.any():
        raise ValueError("Cannot calculate speed_m_per_min from edge length_meter/time_min")
    return float(np.median(speeds[usable]))


class ReachedEdgeSpeeds:
    """Prepare usable geometry edge speeds and endpoint positions once per search call."""

    def __init__(self, urban_graph: UrbanGraph):
        self._graph = urban_graph
        self._nodes = urban_graph.nodes_gdf.index
        edges = urban_graph.edges_gdf
        speeds, usable = _edge_speeds(edges)
        geometry_mask = _geometry_edge_mask(urban_graph)
        if geometry_mask is not None:
            usable &= geometry_mask
        self._speeds = speeds[usable]
        self._u = self._nodes.get_indexer(edges["u"].to_numpy()[usable])
        self._v = self._nodes.get_indexer(edges["v"].to_numpy()[usable])

    def for_nodes(self, reached_nodes: pd.Index) -> float:
        """Return the median speed of usable edges with both endpoints reached."""
        positions = self._nodes.get_indexer(reached_nodes)
        # Reserve the last slot for missing endpoints, which get_indexer maps to -1.
        reached = np.zeros(len(self._nodes) + 1, dtype=bool)
        reached[positions[positions >= 0]] = True
        speeds = self._speeds[reached[self._u] & reached[self._v]]
        return float(np.median(speeds)) if speeds.size else self.fallback_speed

    @cached_property
    def fallback_speed(self) -> float:
        """Use all usable geometry edges, falling back to all graph edges."""
        if self._speeds.size:
            return float(np.median(self._speeds))
        return edge_speed_m_per_min(self._graph)


def radius_buffer_group(
    reachable_graph_nodes_gdf: gpd.GeoDataFrame,
    *,
    weight_value: float,
    weight_type: str,
    speed_m_per_min: float | None,
    max_distance: float | None = None,
) -> BufferGroup:
    """
    Buffers of the reachable nodes by their remaining budget as a distance (the parts of a radius isochrone),
    at most ``max_distance`` metres: the budget left at a node is spent off the network only that far.
    """
    buffer_size = (float(weight_value) - reachable_graph_nodes_gdf["dist"].to_numpy(dtype=float)).clip(min=0.0)

    if weight_type == "time_min":
        if speed_m_per_min is None:
            raise ValueError("speed_m_per_min is required for weight_type='time_min'")
        buffer_size = buffer_size * float(speed_m_per_min)
    if max_distance is not None:
        buffer_size = np.minimum(buffer_size, float(max_distance))
    return point_buffer_group(reachable_graph_nodes_gdf.geometry.to_numpy(), buffer_size, quad_segs=4)


def build_radius_clip_geometry(
    reachable_graph_nodes_gdf: gpd.GeoDataFrame,
    *,
    weight_value: float,
    weight_type: str,
    speed_m_per_min: float | None,
    max_distance: float | None = None,
    max_workers: int | None = None,
):
    group = radius_buffer_group(
        reachable_graph_nodes_gdf,
        weight_value=weight_value,
        weight_type=weight_type,
        speed_m_per_min=speed_m_per_min,
        max_distance=max_distance,
    )
    return buffer_unions([group], max_workers=max_workers)[0]


def ways_road_buffer_group(
    urban_graph: UrbanGraph, reachable_graph_nodes_gdf: gpd.GeoDataFrame, road_buffer_size: float
) -> BufferGroup:
    """
    Buffers of the geometry edges touching reachable nodes. Edges stored once per direction share
    their geometry; each is kept once, which halves the union work without changing its result.
    """
    reachable_node_index = pd.Index(reachable_graph_nodes_gdf.index)
    edges = geometry_edges(urban_graph)
    edge_mask = edges["u"].isin(reachable_node_index) | edges["v"].isin(reachable_node_index)
    lines = shapely.normalize(edges.geometry.to_numpy()[edge_mask.to_numpy()])
    first = ~pd.Index(shapely.to_wkb(lines)).duplicated()
    return BufferGroup(lines[first], float(road_buffer_size), quad_segs=1)


def build_ways_clip_geometry(
    urban_graph: UrbanGraph,
    reachable_graph_nodes_gdf: gpd.GeoDataFrame,
    *,
    weight_value: float,
    weight_type: str,
    speed_m_per_min: float | None,
    road_buffer_size: float,
    max_workers: int | None = None,
):
    radius_group = radius_buffer_group(
        reachable_graph_nodes_gdf,
        weight_value=weight_value,
        weight_type=weight_type,
        speed_m_per_min=speed_m_per_min,
    )
    road_group = ways_road_buffer_group(urban_graph, reachable_graph_nodes_gdf, road_buffer_size)
    _, roads_geom = buffer_unions(
        [radius_group, road_group],
        road_masks={1: (0, reachable_graph_nodes_gdf.geometry.to_numpy())},
        max_workers=max_workers,
    )
    return roads_geom


def separated_buffer_groups(
    points: gpd.GeoDataFrame,
    *,
    weight_value: float,
    weight_type: str,
    step: float,
    speed_m_per_min: float | None = None,
    buffer_ratio: float = 0.7,
) -> tuple[np.ndarray, list[BufferGroup]]:
    """
    Build independent per-step buffer polygons over reachable graph nodes.

    ``points`` must contain point geometry and a ``dist`` column in units of
    ``weight_type``. For ``time_min`` the buffer size is converted to metres via
    ``speed_m_per_min``.
    """

    if points.empty:
        return np.empty(0), []
    if "dist" not in points.columns:
        raise KeyError("points must contain 'dist' column")
    if weight_value < 0:
        raise ValueError(f"weight_value must be >= 0, got {weight_value}")
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    if weight_type == "time_min" and (speed_m_per_min is None or speed_m_per_min <= 0):
        raise ValueError("speed_m_per_min must be positive for weight_type='time_min'")

    points = points.loc[points["dist"].notna()]
    distance = points["dist"].to_numpy(dtype=float)
    dist_for_buffer = distance.clip(min=0.1)
    upper_step = np.minimum((np.floor(dist_for_buffer / float(step)) + 1.0) * float(step), float(weight_value))
    buffer_size = np.maximum(upper_step - dist_for_buffer, 0.0) * float(buffer_ratio)
    if weight_type == "time_min":
        buffer_size = buffer_size * float(speed_m_per_min)

    # the first band is [0, step]: sources at cost 0 belong to it, not to a band of their own
    band = np.minimum(np.maximum(np.ceil(distance / float(step)), 1.0) * float(step), float(weight_value))
    geometries = points.geometry.to_numpy()
    # GeoSeries.buffer uses 16 segments per quadrant.
    positive = buffer_size > 0
    groups = pd.Series(np.flatnonzero(positive)).groupby(band[positive])
    bands, buffers = [], []
    for value, group in groups:
        indices = group.to_numpy()
        bands.append(value)
        buffers.append(point_buffer_group(geometries[indices], buffer_size[indices], quad_segs=16))
    return np.asarray(bands), buffers


def _build_separated_dist_polygons(points: gpd.GeoDataFrame, *, max_workers=None, **kwargs) -> gpd.GeoDataFrame:
    bands, groups = separated_buffer_groups(points, **kwargs)
    geometries = buffer_unions(groups, max_workers=max_workers)
    result = gpd.GeoDataFrame({"dist": bands}, geometry=geometries, crs=points.crs)
    result = result[~result.geometry.is_empty]
    if result.empty:
        return result
    # a face covered by several bands is reached first in the earliest of them
    return overlay_by_value(result, "dist", how="min").explode(ignore_index=True)


def build_stepped_accessibility_geometry(
    urban_graph: UrbanGraph,
    reachable_graph_nodes_gdf: gpd.GeoDataFrame,
    *,
    geometry_type: SteppedGeometryType,
    weight_value: float,
    weight_type: str,
    step: float,
    local_crs: Any,
    mask,
    buffer_factor: float,
    road_buffer_size: float,
    off_network_distance: float | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    if reachable_graph_nodes_gdf.empty:
        return gpd.GeoDataFrame({"dist": []}, geometry=[], crs=local_crs)

    speed_m_per_min = (
        ReachedEdgeSpeeds(urban_graph).for_nodes(reachable_graph_nodes_gdf.index) if weight_type == "time_min" else None
    )
    reachable_graph_nodes_gdf = select_geometry_nodes(urban_graph, reachable_graph_nodes_gdf)

    if geometry_type == "separate":
        result = _build_separated_dist_polygons(
            reachable_graph_nodes_gdf,
            weight_value=float(weight_value),
            weight_type=weight_type,
            step=float(step),
            speed_m_per_min=speed_m_per_min,
            buffer_ratio=buffer_factor,
            max_workers=max_workers,
        )
        if mask is not None and not result.empty:
            result = result.clip(mask, keep_geom_type=True)
        return result

    if geometry_type == "voronoi":
        if mask is None:
            clip_geom = convex_hull(shapely.multipoints(reachable_graph_nodes_gdf.geometry.to_numpy()))
        else:
            clip_geom = mask
    elif geometry_type == "radius":
        clip_geom = build_radius_clip_geometry(
            reachable_graph_nodes_gdf,
            weight_value=float(weight_value),
            weight_type=weight_type,
            speed_m_per_min=speed_m_per_min,
            max_distance=off_network_distance,
            max_workers=max_workers,
        )
    elif geometry_type == "ways":
        clip_geom = build_ways_clip_geometry(
            urban_graph,
            reachable_graph_nodes_gdf,
            weight_value=float(weight_value),
            weight_type=weight_type,
            speed_m_per_min=speed_m_per_min,
            road_buffer_size=road_buffer_size,
            max_workers=max_workers,
        )
    else:
        raise ValueError(f"Unsupported geometry_type={geometry_type!r}")

    if geometry_type != "voronoi" and mask is not None:
        clip_geom = clip_geom.intersection(mask)
    if clip_geom.area == 0:
        return gpd.GeoDataFrame({"dist": []}, geometry=[], crs=local_crs)

    nodes_for_voronoi = reachable_graph_nodes_gdf.copy()
    # the first band is [0, step]: sources at cost 0 belong to it, not to a band of their own
    nodes_for_voronoi["dist"] = np.minimum(
        np.maximum(np.ceil(nodes_for_voronoi["dist"].astype(float).to_numpy() / float(step)), 1.0) * float(step),
        float(weight_value),
    )

    cells = build_voronoi_cells(
        urban_graph,
        nodes_for_voronoi,
        value_column="dist",
        local_crs=local_crs,
        clip_geom=clip_geom if geometry_type != "voronoi" else None,
    )
    result = dissolve_cells(cells, "dist", max_workers=max_workers)
    return result.clip(clip_geom, keep_geom_type=True)
