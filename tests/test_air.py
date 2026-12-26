"""Offline tests of air pollution: emissions, weather, spread, streets and chemistry."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from loguru import logger
from shapely import LineString, Point, box

from objectnat import get_road_emissions, simulate_air_pollution
from objectnat._rust import air_plumes  # pylint: disable=no-name-in-module
from objectnat.methods.air._weather import check_weather, city_turbulence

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


def _weather(hours=48, **columns):
    values = {
        "wind_speed": 4.0,
        "wind_direction": 270.0,
        "temperature": 10.0,
        "radiation": 0.0,
        "cloud_cover": 100.0,
        "mixing_height": 800.0,
    } | columns
    index = pd.date_range("2023-01-01", periods=hours, freq="h")
    return pd.DataFrame({name: np.broadcast_to(value, hours) for name, value in values.items()}, index=index)


def _line(*coords, **columns):
    line = LineString([(_X + x, _Y + y) for x, y in coords])
    return gpd.GeoDataFrame({k: [v] for k, v in columns.items()}, geometry=[line], crs=_CRS)


def _area(x0, y0, x1, y1):
    return gpd.GeoDataFrame(geometry=[box(_X + x0, _Y + y0, _X + x1, _Y + y1)], crs=_CRS)


def _at(raster, x, y):
    a, _, left, _, _, top = raster.transform
    return raster.values[int((top - _Y - y) // a), int((_X + x - left) // a)]


def test_emissions_from_counts_classes_and_tunnels():
    line = LineString([(0, 0), (1, 0)])
    roads = gpd.GeoDataFrame(
        {
            "highway": ["primary", "primary_link", "footway", "primary", "motorway"],
            "aadt": [10_000, None, None, 5_000, None],
            "tunnel": [None, None, None, "yes", None],
        },
        geometry=[line] * 5,
        index=[3, 3, 4, 5, 6],
        crs=_CRS,
    )
    found = get_road_emissions(roads, vehicles_column="aadt", light_factor=0.4, heavy_factor=2.4)
    assert found.vehicles.tolist() == [10_000, 4_200, 0, 5_000, 45_000]
    assert found.emission.iloc[0] == pytest.approx((9_500 * 0.4 + 500 * 2.4) / 1000)
    assert found.emission.iloc[2] == 0 and found.emission.iloc[3] == 0
    assert found.index.equals(roads.index) and "emission" not in roads
    with pytest.raises(ValueError, match="no column"):
        get_road_emissions(roads, vehicles_column="cars")


def test_turbulence_of_day_and_night():
    index = pd.date_range("2023-06-01", periods=2, freq="h")
    table = _weather(2, radiation=[800.0, 0.0], cloud_cover=0.0, temperature=20.0).set_axis(index)
    friction, obukhov, _, convective = city_turbulence(check_weather(table), 1.0)
    assert obukhov[0] < 0 < obukhov[1]
    assert (friction > 0.2).all() and convective[0] > 1 and convective[1] == 0
    calm, windy = (city_turbulence(check_weather(_weather(1, wind_speed=v)), 1.0).friction[0] for v in (1.0, 8.0))
    assert windy > 4 * calm


def test_long_road_across_the_wind_matches_the_column_solution():
    """Far from its ends a road is a line source: concentration = emission / (friction velocity) x table."""
    weather = _weather()
    road = _line((0, -4000), (0, 4000), emission=86.4)  # 1 mg/(m s)
    result = simulate_air_pollution(road, weather, territory=_area(-300, -50, 600, 50), hourly_profile="constant")
    friction = city_turbulence(check_weather(weather), 1.0).friction[0]
    table, _ = air_plumes([(1e5, 750.0)], 1.0, (0.0, 5.0), 2.0, [50.0, 100.0, 300.0, 500.0])
    for x, value in zip((100, 300, 500), table[0][1:]):
        assert _at(result.concentration, x + 5, 5) == pytest.approx(1e-3 * value / friction * 1e6, rel=0.12)
    assert _at(result.concentration, -200, 5) < 0.02 * _at(result.concentration, 200, 5)
    assert _at(result.age, 500, 5) > _at(result.age, 100, 5) > 0


@pytest.mark.parametrize("direction, x, y", [(270, 200, 0), (180, 0, 200), (90, -200, 0), (0, 0, -200)])
def test_wind_direction_is_where_it_blows_from(direction, x, y):
    source = gpd.GeoDataFrame({"emission": [10.0]}, geometry=[Point(_X, _Y)], crs=_CRS)
    result = simulate_air_pollution(
        source, _weather(wind_direction=direction), territory=_area(-300, -300, 300, 300), radius=2000
    )
    assert _at(result.concentration, x, y) > 20 * _at(result.concentration, -x, -y)


def test_result_hardly_depends_on_the_cell():
    """Next to the road a larger cell blurs the road itself, so compare from 80 m on, and the mean of all cells."""
    road = _line((-900, 40), (900, -60), emission=20.0)
    weather = _weather(wind_direction=np.linspace(0, 360, 48, endpoint=False))
    values = [
        simulate_air_pollution(road, weather, territory=_area(-600, -600, 600, 600), cell_size=c).concentration.values
        for c in (10, 20, 60)
    ]
    blocks = values[0].reshape(60, 2, 60, 2).mean(axis=(1, 3))
    y, x = np.mgrid[590:-600:-20, -590:600:20]
    away = np.abs(y - (-10 - x / 18)) > 80
    np.testing.assert_allclose(values[1][away], blocks[away], rtol=0.05)
    assert values[2].mean() == pytest.approx(values[0].mean(), rel=0.03)


def test_sources_add_up_and_background_is_added():
    road = _line((-500, 0), (500, 0), emission=10.0)
    plant = gpd.GeoDataFrame({"emission": [50.0]}, geometry=[box(_X, _Y + 100, _X + 90, _Y + 190)], crs=_CRS)
    kwargs = {"territory": _area(-300, -300, 300, 300), "radius": 3000}
    both = pd.concat([road, plant], ignore_index=True)
    parts = [simulate_air_pollution(s, _weather(), **kwargs).concentration.values for s in (road, plant)]
    total = simulate_air_pollution(both, _weather(), background=7, **kwargs)
    np.testing.assert_allclose(total.concentration.values, sum(parts) + 7, rtol=1e-6)


def test_high_chimney_is_cleaner_nearby():
    source = gpd.GeoDataFrame({"emission": [100.0], "h": [5.0]}, geometry=[Point(_X, _Y)], crs=_CRS)
    kwargs = {"territory": _area(-500, -500, 500, 500), "radius": 3000, "release_height_column": "h"}
    low = simulate_air_pollution(source, _weather(), **kwargs).concentration.values.max()
    high = simulate_air_pollution(source.assign(h=80.0), _weather(), **kwargs).concentration.values.max()
    assert high < low / 50


@pytest.mark.parametrize(
    "heights, fallback, expected",
    [
        ({"height": ["20 m", "20,0"]}, {}, 20),
        ({"building:levels": ["6;8", "6,0"]}, {}, 18),
        ({}, {}, 9),
        ({}, {"default_height": 12.0}, 12),
    ],
)
def test_street_between_buildings_keeps_the_exhaust(heights, fallback, expected):
    road = _line((-400, 0), (400, 0), emission=20.0)
    walls = [box(_X - 150, _Y + s - 6, _X + 150, _Y + s + 6) for s in (-18, 18)]
    buildings = gpd.GeoDataFrame(heights, geometry=walls, crs=_CRS).rename_geometry("shape")
    kwargs = {"territory": _area(-300, -100, 300, 100), "radius": 3000, "cell_size": 4}
    kwargs.update(fallback)
    free = simulate_air_pollution(road, _weather(), max_workers=1, **kwargs)
    street = simulate_air_pollution(road, _weather(), buildings=buildings, max_workers=2, **kwargs)
    added = street.concentration.values - free.concentration.values
    middle = street.streets.iloc[len(street.streets) // 2]
    assert middle.width == pytest.approx(24) and middle.height == pytest.approx(expected)
    assert _at(street.concentration, 0, 2) - _at(free.concentration, 0, 2) == pytest.approx(middle.added, rel=0.05)
    assert added.min() == 0
    assert _at(street.concentration, 0, 60) == pytest.approx(_at(free.concentration, 0, 60))
    assert _at(street.concentration, 250, 2) == pytest.approx(_at(free.concentration, 250, 2))
    one_side = simulate_air_pollution(road, _weather(), buildings=buildings[:1], **kwargs)
    assert one_side.streets.empty


def test_no2_is_limited_by_ozone_and_time():
    road = _line((-500, 0), (500, 0), emission=60.0)
    result = simulate_air_pollution(
        road, _weather(wind_direction=180.0), territory=_area(-100, -50, 100, 600), background=8, radius=3000
    )
    no2, no = result.to_no2(50.0)
    nox = result.concentration.values
    np.testing.assert_allclose(no2.values / 1.88 + no.values / 1.23, nox / 1.88, rtol=1e-6)
    share = no2.values / nox
    assert _at(no2._replace(values=share), 0, 5) < 0.6 < _at(no2._replace(values=share), 0, 500)
    assert result.to_no2(0.0)[0].values.max() < no2.values.max()
    hourly = pd.Series(50.0, index=_weather().index)
    np.testing.assert_allclose(result.to_no2(hourly)[0].values, no2.values)
    with pytest.raises(ValueError, match="ozone"):
        result.to_no2(hourly[:5])


def test_errors_and_missing_emissions(warning_log):
    road = _line((0, 0), (100, 0), emission=1.0)
    with pytest.raises(ValueError, match=r"weather is missing radiation.*wind_speed.*radiation.*mixing_height"):
        simulate_air_pollution(road, _weather().drop(columns="radiation"))
    with pytest.raises(ValueError, match="missing values"):
        simulate_air_pollution(road, _weather(temperature=np.nan))
    with pytest.raises(ValueError, match="24 numbers"):
        simulate_air_pollution(road, _weather(), hourly_profile=[1, 2])
    with pytest.raises(ValueError, match="no column"):
        simulate_air_pollution(road, _weather(), emission_column="nox")
    empty = simulate_air_pollution(road.assign(emission=np.nan), _weather(), background=3, radius=500)
    assert any("without an emission" in message for message in warning_log)
    assert empty.streets.empty and empty.streets.crs == empty.concentration.crs
    assert (empty.concentration.values == 3).all() and np.isnan(empty.age.values).all()


@pytest.mark.parametrize("use_series", [False, True])
def test_polygon_territory_and_worker_count(use_series):
    source = _line((0, 0), (100, 0), emission=10.0).rename_geometry("shape")
    polygon = shapely.Polygon([(_X, _Y), (_X + 100, _Y), (_X, _Y + 100)])
    territory = gpd.GeoSeries([polygon], crs=source.crs) if use_series else polygon
    first = simulate_air_pollution(source, _weather(), territory=territory, radius=500, max_workers=1)
    second = simulate_air_pollution(source, _weather(), territory=territory, radius=500, max_workers=2)
    assert first.concentration.values.shape == (10, 10)
    assert np.isfinite(first.concentration.values[0, -1])
    np.testing.assert_array_equal(first.concentration.values, second.concentration.values)
    with pytest.raises(ValueError, match="sources must have a CRS"):
        simulate_air_pollution(source.set_crs(None, allow_override=True), _weather())
