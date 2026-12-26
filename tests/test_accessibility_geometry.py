import geopandas as gpd
import pandas as pd
import pytest
from iduedu import UrbanGraph
from shapely.geometry import LineString, Point, box

from objectnat import (
    config,
    get_cumulative_opportunities,
    get_graph_coverage,
    get_graph_isochrones,
    get_isochrone_profile,
    get_radius_coverage,
    get_stepped_graph_coverage,
    get_stepped_graph_isochrones,
)

CRS = 32636
SPACING = 100.0


class _WalkingGrid:
    """A 5x5 walking grid in which every walk edge takes one minute, ready for transit to be added."""

    def __init__(self):
        self.nodes, self.edges, self.cells = [], [], {}
        for i in range(5):
            for j in range(5):
                self.cells[(i, j)] = self.add_node(Point(i * SPACING, j * SPACING))
        for (i, j), node in self.cells.items():
            for neighbour in ((i + 1, j), (i, j + 1)):
                if neighbour in self.cells:
                    self.add_edge(node, self.cells[neighbour], 1.0, "walk", oneway=False)

    def add_node(self, geometry, node_type=None):
        self.nodes.append({"node": len(self.nodes), "type": node_type, "geometry": geometry})
        return len(self.nodes) - 1

    def add_route_node(self, cell):
        """A bus route node standing exactly on the walking node of ``cell``."""
        return self.add_node(self.nodes[self.cells[cell]]["geometry"], "bus")

    def add_edge(self, u, v, time_min, edge_type, oneway=True):
        line = LineString([self.nodes[u]["geometry"], self.nodes[v]["geometry"]])
        self.edges.append(
            {
                "u": u,
                "v": v,
                "geometry": line,
                "length_meter": line.length,
                "time_min": time_min,
                "type": edge_type,
                "oneway": oneway,
            }
        )

    def graph(self):
        nodes_gdf = gpd.GeoDataFrame(self.nodes, geometry="geometry", crs=CRS).set_index("node")
        edges_gdf = gpd.GeoDataFrame(self.edges, geometry="geometry", crs=CRS)
        edges_gdf["k"] = edges_gdf.groupby(["u", "v"]).cumcount()
        return UrbanGraph(
            nodes_gdf=nodes_gdf,
            edges_gdf=edges_gdf,
            is_multigraph=True,
            is_directed=True,
            edge_direction_column="oneway",
            crs=CRS,
            graph_type="intermodal",
        )


def _overlap_areas(polygons: gpd.GeoDataFrame) -> dict:
    return {
        (a, b): polygons.loc[a, "geometry"].intersection(polygons.loc[b, "geometry"]).area
        for i, a in enumerate(polygons.index)
        for b in polygons.index[i + 1 :]
    }


@pytest.mark.parametrize("geometry_type", ["voronoi", "radius", "ways"])
def test_stepped_isochrone_bands_ignore_transit_nodes_on_a_stop(geometry_type):
    grid = _WalkingGrid()
    stop = grid.cells[(3, 2)]
    # Two routes call at a stop one minute's walk from the origin; boarding them takes 8 and 11 minutes.
    for wait in (8.0, 11.0):
        route_node = grid.add_route_node((3, 2))
        grid.add_edge(stop, route_node, wait, "boarding")
        grid.add_edge(route_node, stop, 0.0, "alighting")

    result = get_stepped_graph_isochrones(
        grid.graph(),
        origin_nodes=[grid.cells[(2, 2)]],
        weight_type="time_min",
        geometry_type=geometry_type,
        weight_value_cutoff=15,
        step=3,
    )

    bands = result.dissolve(by="time_min")
    overlaps = _overlap_areas(bands)
    assert all(area < 1.0 for area in overlaps.values()), overlaps
    assert pd.Series(bands.index).is_monotonic_increasing
    # The stop belongs to the band it is walked to, not to the bands of the waits for its buses.
    stop_point = grid.nodes[stop]["geometry"].buffer(1.0)
    assert result.loc[result.intersects(stop_point), "time_min"].unique().tolist() == [3.0]


@pytest.mark.parametrize("geometry_type", ["voronoi", "radius", "ways"])
def test_coverage_zones_ignore_transit_nodes_on_a_stop(geometry_type):
    grid = _WalkingGrid()
    near_service, far_service = grid.cells[(0, 2)], grid.cells[(4, 4)]
    stop = grid.cells[(1, 2)]
    # A bus from the stop next to the near service reaches the far one in half a minute. The route
    # node on the stop is therefore nearest to the far service, while the stop itself, where the
    # boarding wait applies, is nearest to the near one.
    boarding_node, alighting_node = grid.add_route_node((1, 2)), grid.add_route_node((4, 4))
    grid.add_edge(stop, boarding_node, 8.0, "boarding")
    grid.add_edge(boarding_node, stop, 0.0, "alighting")
    grid.add_edge(boarding_node, alighting_node, 0.5, "bus")
    grid.add_edge(alighting_node, far_service, 0.0, "alighting")

    zones = get_graph_coverage(
        grid.graph(),
        destination_nodes=[near_service, far_service],
        weight_type="time_min",
        geometry_type=geometry_type,
        weight_value_cutoff=15,
    )

    overlaps = _overlap_areas(zones)
    assert all(area < 1.0 for area in overlaps.values()), overlaps
    stop_point = grid.nodes[stop]["geometry"].buffer(1.0)
    assert zones.index[zones.intersects(stop_point)].tolist() == [near_service]


def test_slopes_in_the_graph_shape_isochrones_and_coverage():
    grid = _WalkingGrid()
    for edge in list(grid.edges):  # a row per direction: a row for both would get their mean time
        edge["oneway"] = True
        grid.add_edge(edge["v"], edge["u"], edge["time_min"], "walk")
    centre = [grid.cells[(2, 2)]]
    slope = grid.graph().add_elevation(lambda x, y: 0.15 * x).apply_grade_speed("tobler")

    def east_minus_west(area):
        middle = 2 * SPACING
        bounds = area.total_bounds
        return (bounds[2] - middle) - (middle - bounds[0])

    options = dict(weight_type="time_min", weight_value_cutoff=1.5, off_network_distance=30)
    # uphill is to the east: from the centre one gets further to the west, to the centre people come from the east
    assert east_minus_west(get_graph_isochrones(slope, origin_nodes=centre, **options)) < -10
    assert east_minus_west(get_graph_coverage(slope, destination_nodes=centre, geometry_type="radius", **options)) > 10
    level = grid.graph().add_elevation(lambda x, y: 0 * x).apply_grade_speed("tobler")
    assert abs(east_minus_west(get_graph_isochrones(level, origin_nodes=centre, **options))) < 1


@pytest.mark.parametrize(
    "method, table_name, columns",
    [
        (get_graph_isochrones, "origins", {"source_node", "geometry"}),
        (get_graph_coverage, "destinations", {"geometry"}),
        (get_stepped_graph_isochrones, "origins", {"length_meter", "geometry"}),
        (get_stepped_graph_coverage, "destinations", {"length_meter", "geometry"}),
    ],
)
def test_graph_accessibility_inputs(method, table_name, columns):
    grid = _WalkingGrid()
    graph = grid.graph()
    node = grid.cells[(2, 2)]
    table = gpd.GeoDataFrame(
        {"length_meter": [-1]}, geometry=[Point(200, 200)], crs=CRS, index=["centre"]
    ).rename_geometry("shape")
    options = dict(weight_type="length_meter", max_workers=1)
    mask = box(110, 110, 290, 290)
    output = method(graph, **{table_name: table}, weight_value_cutoff=300, mask=mask, **options)
    assert set(output.columns) == columns
    assert output.crs == table.crs and not output.empty
    assert output.geometry.covered_by(mask).all()
    with pytest.warns(FutureWarning) as warnings:
        legacy = method(graph, **{f"gdf_{table_name}": table}, weight_value_cutoff=300, zone=mask, **options)
    assert len(warnings) == 2 and legacy.equals(output)
    if "length_meter" in columns:
        assert set(output["length_meter"]) <= {100, 200, 300}

    plain = pd.DataFrame({"site": [node]}, index=table.index)
    as_nodes = method(
        graph,
        **{table_name: plain},
        graph_node_column="site",
        weight_value_cutoff=300,
        mask=gpd.GeoSeries([mask], crs=CRS),
        **options,
    )
    assert as_nodes.equals(output)
    empty = method(graph, **{table_name: plain}, graph_node_column="site", weight_value_cutoff=0, **options)
    assert empty.empty and empty.crs == table.crs and set(empty.columns) == columns

    for invalid, message in [
        (table.set_crs(None, allow_override=True), "CRS"),
        (table.iloc[[]], "empty"),
        (pd.concat([table, table]), "unique"),
        (table.set_geometry([None]), "geometries"),
        (plain.rename(columns={"site": "wrong"}), "node column"),
    ]:
        with pytest.raises(ValueError, match=rf"{table_name}.*{message}"):
            method(graph, **{table_name: invalid}, weight_value_cutoff=300)


def test_coverage_legacy_arguments():
    graph = _WalkingGrid().graph()
    destinations = gpd.GeoDataFrame(geometry=[Point(200, 200)], crs=CRS)
    mask = box(110, 110, 290, 290)
    with pytest.warns(FutureWarning) as warnings:
        legacy = get_graph_coverage(
            graph, gdf_destinations=destinations, zone=mask, geometry_type=None, buffer_factor=0
        )
    assert len(warnings) == 4
    assert legacy.equals(get_graph_coverage(graph, destinations=destinations, mask=mask))


def test_snap_warning_and_opportunities():
    graph = _WalkingGrid().graph()
    origins = gpd.GeoDataFrame(geometry=[Point(-500_000, 200), Point(0, 200)], crs=CRS, index=["a", "a"])
    opportunities = gpd.GeoDataFrame(geometry=[Point(100, 200), Point(200, 200)], crs=CRS).rename_geometry("place")
    messages = []
    sink = config.logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        get_graph_isochrones(graph, origins=origins.iloc[:1], weight_value_cutoff=2)
        counts = get_cumulative_opportunities(
            graph, origins=origins, opportunities=opportunities, weight_value_cutoff=2, max_workers=2
        )
    finally:
        config.logger.remove(sink)
    assert len([m for m in messages if "origins: 1 objects" in m and "500000 m" in m]) == 2
    with pytest.warns(FutureWarning) as warnings:
        legacy = get_cumulative_opportunities(
            graph, gdf_from=origins, gdf_opportunities=opportunities, weight_value_cutoff=2, max_workers=1
        )
    assert len(warnings) == 2 and legacy.equals(counts)
    assert counts.index.equals(origins.index)
    assert counts["opportunities"].tolist() == [2, 2]
    assert counts["nearest"].tolist() == [1, 1]


def test_radius_coverage_polygons():
    destinations = gpd.GeoDataFrame(
        {"kind": ["school", "shop"]},
        geometry=[box(100, 180, 120, 200), box(250, 180, 270, 200)],
        crs=CRS,
        index=["site", "site"],
    ).rename_geometry("footprint")
    mask = box(90, 150, 300, 230)
    result = get_radius_coverage(destinations, 30, mask=mask)
    assert set(result["kind"]) == {"school", "shop"}
    assert result.crs == destinations.crs
    assert result.geometry.difference(mask).area.max() < 1e-6
    with pytest.warns(FutureWarning, match="gdf_from"):
        legacy = get_radius_coverage(gdf_from=destinations, radius=30, mask=mask)
    assert legacy.equals(result)
    assert get_radius_coverage(destinations, 30, 8, mask=mask).area.sum() == pytest.approx(result.area.sum(), rel=0.02)
    with pytest.raises(ValueError, match="destinations.*CRS"):
        get_radius_coverage(destinations.set_crs(None, allow_override=True), 30)
    empty = get_radius_coverage(destinations.iloc[:0], 30)
    assert empty.empty and empty.crs == result.crs and set(empty.columns) == set(result.columns)


def test_profile_legacy_keywords():
    grid = _WalkingGrid()
    start = grid.add_route_node((2, 2))
    end = grid.add_route_node((3, 2))
    grid.add_edge(start, end, 1, "bus")
    grid.edges[-1].update(pattern_id=1, stop_position=0)
    graph = grid.graph()
    graph.timetable = pd.DataFrame(
        {
            "pattern_id": [1, 1],
            "trip_id": [1, 1],
            "stop_position": [0, 1],
            "arrival_min": [480, 481],
            "departure_min": [480, 481],
        }
    )
    origins = pd.DataFrame({"graph_node_id": [grid.cells[(2, 2)]]}, index=["centre"])
    mask = box(110, 110, 290, 290)
    options = dict(departure_times=["08:00"], weight_value_cutoff=3, max_workers=1)
    with pytest.warns(FutureWarning) as warnings:
        legacy = get_isochrone_profile(graph, gdf_origins=origins, zone=mask, **options)
    assert len(warnings) == 2
    profile = get_isochrone_profile(graph, origins=origins, mask=mask, **options)
    assert profile.equals(legacy)
    assert profile.index.tolist() == ["centre"]
    assert profile["departure_time"].tolist() == ["08:00"]
