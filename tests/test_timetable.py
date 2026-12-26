import geopandas as gpd
import numpy as np
import pytest

from objectnat import (
    get_coverage_raster,
    get_cumulative_opportunities,
    get_graph_coverage,
    get_graph_isochrones,
    get_isochrone_profile,
    get_isochrone_raster,
    get_stepped_graph_coverage,
    get_stepped_graph_isochrones,
)

pytestmark = pytest.mark.network

MORNING = ("07:00", "09:00", 5)


@pytest.fixture(scope="module")
def metro():
    """Vasileostrovskaya metro station: trams, trolleybuses and buses nearby."""
    return gpd.GeoDataFrame(geometry=gpd.points_from_xy([30.2783], [59.9425]), crs=4326)


@pytest.fixture(scope="module")
def living(buildings_data):
    return buildings_data[buildings_data["demand"] > 0].reset_index(drop=True)


def _area(gdf) -> float:
    return float(gdf.to_crs(32636).area.sum())


def _iso_area(graph, origin, **kwargs) -> float:
    return _area(get_graph_isochrones(graph, origins=origin, weight_value_cutoff=20, **kwargs))


def test_isochrones_without_options_ignore_the_timetable(intermodal_osm_1114252, timetable_osm_1114252, metro):
    assert _iso_area(timetable_osm_1114252, metro) == pytest.approx(_iso_area(intermodal_osm_1114252, metro))


def test_isochrones_depend_on_departure_time(timetable_osm_1114252, metro):
    night = _iso_area(timetable_osm_1114252, metro, departure_time="03:00")
    morning = _iso_area(timetable_osm_1114252, metro, departure_time=MORNING, stat="median")
    assert morning > night * 1.3


def test_isochrone_stats_are_ordered(timetable_osm_1114252, metro):
    areas = {
        stat: _iso_area(timetable_osm_1114252, metro, departure_time=MORNING, stat=stat)
        for stat in ("min", "median", 85, "mean", "max")
    }
    assert areas["min"] >= areas["median"] >= areas[85] >= areas["max"]
    # the cutoff applies to the mean cost, which lies between the best and the worst departure
    assert areas["min"] >= areas["mean"] >= areas["max"]


def test_isochrones_without_transfers_are_not_larger(timetable_osm_1114252, metro):
    unlimited = _iso_area(timetable_osm_1114252, metro, departure_time=MORNING, stat="median")
    direct = _iso_area(timetable_osm_1114252, metro, departure_time=MORNING, stat="median", max_transfers=0)
    assert direct <= unlimited * 1.001


def test_stepped_isochrones_with_departure_time(timetable_osm_1114252, metro):
    stepped = get_stepped_graph_isochrones(
        timetable_osm_1114252,
        origins=metro,
        weight_value_cutoff=20,
        step=5,
        departure_time=MORNING,
        stat="median",
    )
    assert sorted(stepped["time_min"].unique()) == [5, 10, 15, 20]


def test_coverage_with_arrival_time(timetable_osm_1114252, services_data):
    static = get_graph_coverage(timetable_osm_1114252, destinations=services_data, weight_value_cutoff=15)
    timed = get_graph_coverage(
        timetable_osm_1114252,
        destinations=services_data,
        weight_value_cutoff=15,
        arrival_time=("08:00", "09:00", 10),
        stat=85,
    )
    night = get_graph_coverage(
        timetable_osm_1114252, destinations=services_data, weight_value_cutoff=15, arrival_time="03:30"
    )
    assert len(timed) == len(static)
    assert _area(night) < _area(timed)
    stepped = get_stepped_graph_coverage(
        timetable_osm_1114252,
        geometry_type="radius",
        destinations=services_data,
        weight_value_cutoff=15,
        step=5,
        arrival_time="08:30",
    )
    assert set(stepped["time_min"].unique()) <= {5, 10, 15}


def test_isochrone_profile(timetable_osm_1114252, metro):
    times = ["03:00", "08:00", "13:00", 18 * 60]
    profile = get_isochrone_profile(timetable_osm_1114252, origins=metro, weight_value_cutoff=20, departure_times=times)
    assert profile["departure_time"].tolist() == ["03:00", "08:00", "13:00", "18:00"]
    assert {"area", "source_node", "geometry"} <= set(profile.columns)
    assert profile.crs == metro.crs
    areas = profile.set_index("departure_time")["area"]
    assert areas["08:00"] > areas["03:00"] * 1.3
    exact = get_isochrone_profile(
        timetable_osm_1114252, origins=metro, weight_value_cutoff=20, departure_times=["08:00"], window_min=None
    )
    assert exact["area"].iloc[0] == pytest.approx(_area(exact), rel=0.01)


def test_isochrone_profile_rejects_bad_input(timetable_osm_1114252, metro):
    with pytest.raises(ValueError, match="departure_times"):
        get_isochrone_profile(timetable_osm_1114252, origins=metro, weight_value_cutoff=20, departure_times=[])
    with pytest.raises(ValueError, match="window_min"):
        get_isochrone_profile(
            timetable_osm_1114252, origins=metro, weight_value_cutoff=20, departure_times=["08:00"], window_min=0
        )


def test_cumulative_opportunities(timetable_osm_1114252, living, services_data):
    common = {"origins": living, "opportunities": services_data, "weight_value_cutoff": 20}
    walk = get_cumulative_opportunities(timetable_osm_1114252, arrival_time="03:30", **common)
    morning = get_cumulative_opportunities(timetable_osm_1114252, arrival_time=MORNING, stat="median", **common)
    direct = get_cumulative_opportunities(
        timetable_osm_1114252, arrival_time=MORNING, stat="median", max_transfers=0, **common
    )
    assert len(morning) == len(living)
    assert morning.index.equals(living.index)
    assert "opportunities" not in living.columns
    counts = morning["opportunities"].to_numpy()
    assert counts.min() >= 0 and counts.max() <= len(services_data)
    assert counts.mean() > walk["opportunities"].mean() * 1.2
    assert (direct["opportunities"] <= counts).all()
    reached = counts > 0
    assert morning["nearest"][reached].between(0, 20).all()
    assert morning["nearest"][~reached].isna().all()


def test_cumulative_opportunities_weight_column(timetable_osm_1114252, living, services_data):
    counted = get_cumulative_opportunities(
        timetable_osm_1114252, origins=living, opportunities=services_data, weight_value_cutoff=10
    )
    summed = get_cumulative_opportunities(
        timetable_osm_1114252,
        origins=living,
        opportunities=services_data,
        weight_value_cutoff=10,
        weight_column="capacity",
    )
    assert (summed["opportunities"] >= counted["opportunities"]).all()
    assert np.array_equal(summed["nearest"].isna(), counted["nearest"].isna())
    with pytest.raises(ValueError, match="missing"):
        get_cumulative_opportunities(
            timetable_osm_1114252,
            origins=living,
            opportunities=services_data,
            weight_value_cutoff=10,
            weight_column="missing",
        )


def test_cumulative_opportunities_opening_hours(timetable_osm_1114252, living, services_data):
    rng = np.random.default_rng(1)
    services = services_data.assign(
        opens="08:00", closes=rng.choice(["15:00", "19:00", "21:00"], len(services_data), p=[0.6, 0.3, 0.1])
    )
    common = {
        "origins": living,
        "opportunities": services,
        "weight_value_cutoff": 20,
        "opens_column": "opens",
        "closes_column": "closes",
    }
    day = get_cumulative_opportunities(timetable_osm_1114252, arrival_time="10:00", **common)["opportunities"]
    evening = get_cumulative_opportunities(timetable_osm_1114252, arrival_time="20:30", **common)["opportunities"]
    night = get_cumulative_opportunities(timetable_osm_1114252, arrival_time="23:00", **common)
    assert (evening <= day).all() and evening.mean() < day.mean()
    assert evening.max() <= (services["closes"] == "21:00").sum()
    assert (night["opportunities"] == 0).all() and night["nearest"].isna().all()


def test_cumulative_opportunities_empty_and_invalid(timetable_osm_1114252, living, services_data):
    empty = get_cumulative_opportunities(
        timetable_osm_1114252, origins=living, opportunities=services_data.iloc[:0], weight_value_cutoff=20
    )
    assert (empty["opportunities"] == 0).all()
    with pytest.raises(ValueError, match="weight_value_cutoff"):
        get_cumulative_opportunities(
            timetable_osm_1114252, origins=living, opportunities=services_data, weight_value_cutoff=0
        )


def test_rasters_depend_on_the_timetable(timetable_osm_1114252, metro):
    options = {"weight_value_cutoff": 20, "cell_size": 20}

    def cells(raster):
        return int(np.isfinite(raster.values).sum())

    night = get_isochrone_raster(timetable_osm_1114252, origins=metro, departure_time="03:00", **options)
    morning = get_isochrone_raster(
        timetable_osm_1114252, origins=metro, departure_time=MORNING, stat="median", **options
    )
    assert cells(morning) > cells(night) * 1.2
    night = get_coverage_raster(timetable_osm_1114252, destinations=metro, arrival_time="03:00", **options).cost
    morning = get_coverage_raster(
        timetable_osm_1114252, destinations=metro, arrival_time=MORNING, stat="median", **options
    ).cost
    assert cells(morning) > cells(night) * 1.2
