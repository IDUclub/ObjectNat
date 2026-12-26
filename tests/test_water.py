"""Offline tests for water network hydraulics and spill transport."""

import geopandas as gpd
import numpy as np
import pytest
from loguru import logger
from shapely import LineString, Point, box

from objectnat import Raster, get_water_network, simulate_spill

_X, _Y = 500_000, 6_600_000
_CRS = 32636


@pytest.fixture
def warning_log():
    messages = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink)


def _point(x, y=0):
    return Point(_X + x, _Y + y)


def _line(*coords):
    return LineString([_point(*coord) for coord in coords])


def _box(x0, y0, x1, y1):
    return box(_X + x0, _Y + y0, _X + x1, _Y + y1)


def _frame(geometry=(), **columns):
    return gpd.GeoDataFrame(columns, geometry=list(geometry), crs=_CRS)


def _gauges(*points, discharge):
    return _frame([_point(*point) for point in points], discharge=discharge)


def _straight(length=10_000):
    rivers = _frame([_line((0, 0), (length, 0))], width=["12 m"], name=["River"])
    return get_water_network(rivers, _frame(), runoff=0, gauges=_gauges((0, 0), discharge=[12]))


def _balance(result, mass):
    assert result.balance["released"] == pytest.approx(mass, abs=1e-6)
    accounted = sum(result.balance[name] for name in ("remaining", "decayed", "left"))
    assert accounted == pytest.approx(mass, abs=1e-6)


def test_straight_river_travel_time_and_mass():
    network = _straight()
    spill = _frame([_point(0)], mass=[100])
    fine, coarse = (simulate_spill(network, spill, duration=10, river_cell_size=length) for length in (100, 500))
    peaks = []
    for result in (fine, coarse):
        row = result.reaches.iloc[-1]
        distance = row.geometry.centroid.x - _X
        expected_hours = distance / network.reaches.velocity.iloc[0] / 3600
        assert row.peak_time == pytest.approx(expected_hours, rel=0.05)
        assert row.arrival_time < row.peak_time
        _balance(result, 100)
        peaks.append(row.peak_time)
    assert peaks[0] == pytest.approx(peaks[1], rel=0.05)


def test_parallel_reaches_split_and_join():
    rivers = _frame(
        [
            _line((0, 0), (1000, 0)),
            _line((1000, 0), (2000, 300), (3000, 0)),
            _line((1000, 0), (2000, -300), (3000, 0)),
            _line((3000, 0), (5000, 0)),
        ],
        name=["head", "wide", "narrow", "tail"],
        width=[10, "16", "8 m", 10],
    )
    network = get_water_network(rivers, _frame(), runoff=0, gauges=_gauges((0, 0), discharge=[30]))
    reaches = network.reaches.set_index("name")
    assert reaches.loc["wide", "u"] == reaches.loc["narrow", "u"]
    assert reaches.loc["wide", "v"] == reaches.loc["narrow", "v"]
    assert reaches.loc["wide", "discharge"] / reaches.loc["narrow", "discharge"] == pytest.approx(2**1.5)
    assert reaches.loc["wide", "discharge"] + reaches.loc["narrow", "discharge"] == pytest.approx(30)
    assert reaches.loc["tail", "discharge"] == pytest.approx(30)
    result = simulate_spill(network, _frame([_point(0)], mass=[10]), duration=8)
    assert set(result.reaches.name) == {"head", "wide", "narrow", "tail"}
    _balance(result, 10)


def test_reversed_line_flows_toward_border_and_does_not_return():
    rivers = _frame(
        [_line((0, 0), (3000, 0)), _line((6000, 0), (3000, 0)), _line((6000, 0), (9000, 0))],
        name=["head", "reversed", "tail"],
        width=[10, 10, 10],
    )
    network = get_water_network(
        rivers,
        _frame(),
        territory=_box(-4000, -4000, 9200, 4000),
        runoff=0,
        gauges=_gauges((0, 0), discharge=[10]),
    )
    reaches = network.reaches.set_index("name")
    np.testing.assert_allclose(reaches.discharge, 10)
    assert reaches.loc["reversed", "geometry"].coords[0] == (_X + 3000, _Y)
    assert reaches.loc["reversed", "geometry"].coords[-1] == (_X + 6000, _Y)
    assert network.nodes.index[network.nodes.outlet].tolist() == [reaches.loc["tail", "v"]]
    result = simulate_spill(network, _frame([_point(8990)], mass=[5]), duration=3)
    assert set(result.reaches.name) == {"tail"}
    assert result.balance["left"] == pytest.approx(5, abs=1e-6)
    _balance(result, 5)


def test_clean_tributary_dilutes():
    rivers = _frame(
        [_line((0, 0), (4000, 0)), _line((4000, -4000), (4000, 0)), _line((4000, 0), (8000, 0))],
        name=["upstream", "tributary", "downstream"],
        width=[10, 10, 10],
    )
    network = get_water_network(rivers, _frame(), runoff=0, gauges=_gauges((0, 0), (4000, -4000), discharge=[10, 10]))
    result = simulate_spill(network, _frame([_point(0)], mass=[100]), duration=12)
    upstream_cells = result.reaches[result.reaches.name == "upstream"]
    upstream = upstream_cells.iloc[len(upstream_cells) // 2]
    downstream = result.reaches[result.reaches.name == "downstream"].iloc[-1]
    assert downstream.discharge == pytest.approx(2 * upstream.discharge)
    assert downstream.dose == pytest.approx(upstream.dose / 2, rel=0.04)
    assert "tributary" not in set(result.reaches.name)
    _balance(result, 100)


def test_lake_connects_inflow_and_outflow():
    rivers = _frame([_line((0, 0), (2100, 0)), _line((3900, 0), (6000, 0))], width=[10, 10], name=["in", "out"])
    lake = _frame([_box(2000, -1000, 4000, 1000)], mean_depth=[1.5])
    network = get_water_network(rivers, lake, runoff=0, gauges=_gauges((0, 0), discharge=[80]))
    np.testing.assert_allclose(network.reaches.discharge, 80)
    assert network.open_water.mean_depth.iloc[0] == pytest.approx(1.5)
    result = simulate_spill(network, _frame([_point(1000)], mass=[100]), duration=16, frames=(0, 8))
    assert set(result.reaches.name) == {"in", "out"}
    assert result.balance["left"] > 5
    assert isinstance(result.open_water[0].current_x, Raster)
    river, basins = result.at(8)
    assert (river.concentration >= 0).all()
    assert basins[0].crs == network.crs
    assert not result.at(0)[0].concentration.any()
    _balance(result, 100)


def test_sea_is_on_the_right_of_the_coast():
    coast = _frame([_line((0, -4000), (0, 0)), _line((0, 0), (0, 4000))])
    territory = _box(-3000, -3000, 3000, 3000)
    network = get_water_network(None, coastline=coast, territory=territory)
    assert network.open_water.sea.tolist() == [True]
    sea = network.open_water.geometry.iloc[0]
    assert sea.covers(_point(2000))
    assert not sea.covers(_point(-2000))
    assert sea.area == pytest.approx(territory.area / 2)


def test_gauges_correct_sequentially_and_warn_about_distance(warning_log):
    river = _frame([_line((0, 0), (8000, 0))], width=[" 8.5 m "])
    gauges = _gauges((500, 0), (1000, 2100), discharge=[40, 17])
    network = get_water_network(river, _frame(), gauges=gauges)
    assert any("more than 2 km" in message for message in warning_log)
    assert network.reaches.discharge.iloc[0] == pytest.approx(17)
    assert network.reaches.width.iloc[0] == pytest.approx(8.5)
    assert network.reaches.mapped_width.iloc[0]


def test_polygon_width_takes_precedence_over_tag():
    river = _frame([_line((0, 0), (6000, 0))], width=["10 m"])
    water = _frame([_box(-100, -20, 6100, 20)])
    network = get_water_network(river, water)
    assert network.reaches.width.iloc[0] == pytest.approx(40)
    assert network.reaches.mapped_width.iloc[0]


def test_spill_near_end_of_long_reach_continues_downstream():
    rivers = _frame(
        [_line((0, 0), (20_000, 0)), _line((20_000, 0), (20_500, 500)), _line((20_000, 0), (20_500, -500))],
        width=[10, 10, 10],
        name=["main", "north", "south"],
    )
    network = get_water_network(rivers, _frame(), runoff=0, gauges=_gauges((0, 0), discharge=[50]))
    result = simulate_spill(network, _frame([_point(19_990)], mass=[4]), duration=1)
    assert set(result.reaches.name) == {"main", "north", "south"}
    assert result.balance["left"] > 3.9
    _balance(result, 4)


def test_westerly_wind_moves_floating_spill_east_in_closed_lake():
    lake = _frame([_box(-1100, -1100, 1100, 1100)], mean_depth=[3])
    network = get_water_network(gpd.GeoDataFrame(geometry=[]), lake)
    spills = _frame([_point(50, 50)], mass=[10])
    result = simulate_spill(network, spills, duration=1, wind_speed=5, wind_direction=270, floating=True, frames=(1,))
    assert result.reaches.empty and result.reaches.crs == network.crs
    assert {"reach", "peak", "arrival_time"}.issubset(result.reaches.columns)
    assert result.summary["river_cells"] == 0
    raster = result.at(1)[1][0]
    x = raster.bounds[0] + raster.cell_size * (np.arange(raster.values.shape[1]) + 0.5)
    mass_x = np.nansum(raster.values, axis=0)
    assert np.average(x, weights=mass_x) > _X + 300
    assert result.balance["left"] == 0
    _balance(result, 10)


def test_half_life_and_overlapping_releases_in_closed_lake():
    network = get_water_network(_frame(), _frame([_box(-1100, -1100, 1100, 1100)]))
    spills = _frame([_point(0), _point(200)], mass=[8, 4], start=[np.nan, 1], release_duration=[np.nan, 2])
    result = simulate_spill(network, spills, duration=2, half_life=2, threshold=1e9)
    _balance(result, 10)
    assert result.balance["remaining"] == pytest.approx(
        4 + sum(0.5 * 2 ** (-hours / 2) for hours in (1, 0.75, 0.50, 0.25)), abs=1e-6
    )
    assert np.isnan(result.open_water[0].arrival_time.values).all()


def test_far_spills_are_skipped_in_input_order(warning_log):
    network = _straight()
    spills = _frame([_point(100, 3000), _point(0)], mass=[13, 7])
    result = simulate_spill(network, spills, duration=1)
    assert any("Skipped 1 spill" in message for message in warning_log)
    _balance(result, 7)
    with pytest.raises(ValueError, match="spills.*max_distance"):
        simulate_spill(network, spills.iloc[:1], duration=1)
    assert sum("Skipped 1 spill" in message for message in warning_log) == 2


def test_geographic_input_is_reprojected_to_estimated_utm():
    waterways = _frame([_line((0, 0), (6000, 0))]).to_crs(4326)
    network = get_water_network(waterways, _frame())
    result = simulate_spill(network, _frame([_point(10)], mass=[1]).to_crs(4326), duration=1)
    assert network.crs.to_epsg() == _CRS
    assert network.nodes.crs == network.open_water.crs == result.reaches.crs == network.crs
    assert network.reaches.length_meter.iloc[0] == pytest.approx(6000, abs=0.01)


def test_open_coastline_is_reported(warning_log):
    rivers = _frame([_line((500, y), (2500, y)) for y in (-2000, 0, 2000)], width=[5, 5, 5])
    coast = _frame([_line((0, -4000), (0, 4000))])
    get_water_network(rivers, _frame(), coastline=coast, territory=_box(-3000, -3000, 3000, 3000))
    assert any("coastline does not reach" in message for message in warning_log)


def test_river_and_spill_input_normalization():
    river = _frame([_line((0, 0), (1000, 0)), None], width=[10, 10]).rename_geometry("shape")
    river.index = ["river", "river"]
    territory = gpd.GeoSeries([_box(-1000, -1000, 2000, 1000)], crs=_CRS)
    with pytest.raises(ValueError, match="waterways must have a CRS"):
        get_water_network(river.set_crs(None, allow_override=True), territory=territory)
    network = get_water_network(river, territory=territory, max_workers=1)
    spill = _frame([_point(0)], mass=[1]).rename_geometry("location")
    with pytest.raises(ValueError, match="spills must have a CRS"):
        simulate_spill(network, spill.set_crs(None, allow_override=True), duration=1)
    first = simulate_spill(network, spill, duration=1, max_workers=1)
    second = simulate_spill(network, spill, duration=1, max_workers=2)
    assert first.balance == second.balance
    np.testing.assert_array_equal(first.reaches.peak, second.reaches.peak)
