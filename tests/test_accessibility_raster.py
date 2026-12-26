import geopandas as gpd
import numpy as np
import pytest
from iduedu import UrbanGraph
from shapely import LineString, Point, box

from objectnat import get_coverage_raster, get_isochrone_raster

CRS = 32636
SPEED = 80.0  # metres per minute


def _graph(points, edges, *, oneway=False):
    nodes = gpd.GeoDataFrame(geometry=[Point(p) for p in points], crs=CRS)
    lines = [LineString([points[u], points[v]]) for u, v in edges]
    table = gpd.GeoDataFrame({"u": [u for u, _ in edges], "v": [v for _, v in edges]}, geometry=lines, crs=CRS)
    table["length_meter"] = table.length
    table["time_min"] = table.length / SPEED
    table["type"] = "walk"
    table["oneway"] = oneway
    return UrbanGraph(
        nodes_gdf=nodes,
        edges_gdf=table,
        graph_type="walk",
        is_multigraph=False,
        is_directed=True,
        edge_direction_column="oneway",
    )


def _at(raster, x, y):
    cell, _, left, _, _, top = raster.transform
    assert raster.bounds[0] <= x <= raster.bounds[2] and raster.bounds[1] <= y <= raster.bounds[3]
    return raster.values[int((top - y) // cell), int((x - left) // cell)]


@pytest.fixture(name="street")
def _street():
    return _graph([(0, 0), (400, 0)], [(0, 1)])


@pytest.fixture(name="ring")
def _ring():
    """Two long streets 200 m apart with one crossing: from the first node the far one is 600 m away, or 200 m across."""
    return _graph([(0, 0), (400, 0), (400, 200), (-900, 200)], [(0, 1), (1, 2), (2, 3)])


def test_cost_grows_along_and_away_from_the_street(street):
    raster = get_isochrone_raster(street, origin_nodes=[0], weight_type="length_meter", cell_size=2)
    assert _at(raster, 201, 1) == pytest.approx(201, abs=3)
    assert _at(raster, 201, 101) == pytest.approx(np.hypot(201, 101), abs=5)  # straight across open ground
    assert np.isfinite(_at(raster, 201, 145))
    assert raster.bounds[3] == pytest.approx(150, abs=2)
    minutes = get_isochrone_raster(street, origin_nodes=[0], cell_size=2)
    np.testing.assert_allclose(minutes.values * SPEED, raster.values, atol=1e-6)


def test_has_no_steps(street):
    raster = get_isochrone_raster(street, origin_nodes=[0], weight_value_cutoff=5, cell_size=4)
    for axis in (0, 1):
        assert np.nanmax(np.abs(np.diff(raster.values, axis=axis))) <= 4 / SPEED * 1.5


def test_a_walk_across_the_block_is_not_a_shortcut(ring):
    raster = get_isochrone_raster(
        ring, origin_nodes=[0], weight_type="length_meter", cell_size=4, off_network_distance=None
    )
    assert _at(raster, 200, 201) == pytest.approx(800, abs=8)
    assert _at(raster, 0, 201) == pytest.approx(1000, abs=8)
    assert _at(raster, 0, 100) == pytest.approx(100, abs=8)


def test_streets_beyond_the_cutoff_are_not_crossed(ring):
    raster = get_isochrone_raster(
        ring,
        origin_nodes=[0],
        weight_type="length_meter",
        weight_value_cutoff=450,
        cell_size=4,
        off_network_distance=None,
    )
    assert np.isfinite(_at(raster, 100, 190))
    assert np.isnan(_at(raster, 100, 201))
    assert np.isnan(_at(raster, 100, 220))


def test_buildings_are_walked_around_and_filled(street):
    wall = gpd.GeoDataFrame(geometry=[box(-300, 20, 250, 40)], crs=CRS)
    options = {"origin_nodes": [0], "weight_type": "length_meter", "cell_size": 4}
    free = get_isochrone_raster(street, **options)
    around = get_isochrone_raster(street, buildings=wall.to_crs(4326), **options)
    assert _at(free, 1, 50) == pytest.approx(50, abs=5)
    assert _at(around, 1, 50) == pytest.approx(505, abs=25)
    assert _at(around, 1, 22) < 35  # inside the building: from the nearest cell outside
    assert _at(around, 200, 10) == pytest.approx(_at(free, 200, 10))


def test_closed_yards_have_a_value_and_barriers_do_not(street):
    yard = box(100, 20, 200, 120).difference(box(120, 40, 180, 100))
    options = {"origin_nodes": [0], "cell_size": 4}
    filled = get_isochrone_raster(street, buildings=gpd.GeoDataFrame(geometry=[yard], crs=CRS), **options)
    assert np.isfinite(_at(filled, 150, 70))
    water = get_isochrone_raster(street, barriers=box(-500, 20, 900, 60), **options)
    assert np.isnan(_at(water, 150, 40))
    assert np.isnan(_at(water, 150, 80))


def test_bridges_cross_barriers(ring):
    raster = get_isochrone_raster(ring, origin_nodes=[0], cell_size=4, barriers=box(-500, 80, 900, 120))
    assert np.isfinite(_at(raster, 400, 100))
    assert np.isnan(_at(raster, 200, 100))


def test_mask_sets_the_grid(street):
    raster = get_isochrone_raster(street, origin_nodes=[0], cell_size=5, mask=box(100, -50, 200, 50))
    assert raster.bounds == (100, -50, 200, 50)
    triangle = gpd.GeoSeries([LineString([(100, -50), (200, -50), (100, 50)]).convex_hull], crs=CRS)
    assert np.isnan(_at(get_isochrone_raster(street, origin_nodes=[0], cell_size=5, mask=triangle), 190, 40))


def test_coverage_splits_the_street_between_destinations(street):
    schools = gpd.GeoDataFrame(geometry=[Point(400, 0), Point(0, 0)], crs=CRS, index=["east", "west"])
    cost, zone = get_coverage_raster(street, destinations=schools, weight_type="length_meter", cell_size=4)
    assert _at(zone, 100, 30) == 1
    assert _at(zone, 300, 30) == 0
    assert np.nanmax(cost.values) <= 200 + 150 + 8
    np.testing.assert_array_equal(np.isnan(cost.values), np.isnan(zone.values))


def test_coverage_of_destinations_at_one_node(street):
    zone = get_coverage_raster(street, destination_nodes=[1, 1, 0], cell_size=5).zone
    assert set(np.unique(zone.values[np.isfinite(zone.values)])) == {0, 2}


def test_one_way_streets_have_a_direction():
    graph = _graph([(0, 0), (400, 0)], [(0, 1)], oneway=True)
    outward = get_isochrone_raster(graph, origin_nodes=[0], weight_type="length_meter", cell_size=5)
    assert _at(outward, 300, 1) == pytest.approx(300, abs=6)
    with pytest.raises(ValueError, match="no street is reached"):
        get_isochrone_raster(graph, origin_nodes=[1], weight_type="length_meter", cell_size=5)
    inward = get_coverage_raster(graph, destination_nodes=[1], weight_type="length_meter", cell_size=5).cost
    assert _at(inward, 300, 1) == pytest.approx(100, abs=6)


@pytest.mark.parametrize(
    "options", [{"cell_size": 0}, {"weight_type": "speed"}, {"off_network_distance": -1}, {"weight_value_cutoff": -1}]
)
def test_rejects_wrong_arguments(street, options):
    with pytest.raises(ValueError):
        get_isochrone_raster(street, origin_nodes=[0], **options)
