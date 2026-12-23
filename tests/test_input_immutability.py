"""Regression tests for noise/visibility defects; none of them need Overpass."""

import geopandas as gpd
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import Point, box

from objectnat import calculate_simplified_noise_frame, simulate_noise_grid

SOURCE_LON_LAT = (30.27, 59.935)


@pytest.fixture
def source_point_4326():
    # Non-default index: the function must not rely on (or alter) the caller's index.
    return gpd.GeoDataFrame(geometry=[Point(*SOURCE_LON_LAT)], index=[7], crs=4326)


@pytest.fixture
def single_obstacle_4326(source_point_4326):
    local_crs = source_point_4326.estimate_utm_crs()
    p = source_point_4326.to_crs(local_crs).geometry.iloc[0]
    obstacle = box(p.x + 5, p.y - 5, p.x + 15, p.y + 5)
    return gpd.GeoDataFrame({"name": ["wall"]}, geometry=[obstacle], crs=local_crs).to_crs(4326)


@pytest.fixture
def empty_obstacles_4326():
    return gpd.GeoDataFrame(geometry=[], crs=4326)


def _run_simplified(noise_sources, obstacles):
    return calculate_simplified_noise_frame(noise_sources, obstacles, 20, target_noise_db=50, db_sim_step=5)


@pytest.mark.parametrize("obstacles_fixture", ["single_obstacle_4326", "empty_obstacles_4326"])
def test_simplified_noise_frame_does_not_mutate_inputs(request, source_point_4326, obstacles_fixture):
    obstacles = request.getfixturevalue(obstacles_fixture)
    noise_sources = source_point_4326.assign(source_noise_db=60, geometric_mean_freq_hz=2000)
    sources_before = noise_sources.copy()
    obstacles_before = obstacles.copy()

    result = _run_simplified(noise_sources, obstacles)

    assert_geodataframe_equal(noise_sources, sources_before)
    assert_geodataframe_equal(obstacles, obstacles_before)
    assert noise_sources.crs == sources_before.crs
    assert not result.empty
    assert result.crs == sources_before.crs


@pytest.mark.parametrize("obstacles_fixture", ["single_obstacle_4326", "empty_obstacles_4326"])
def test_simulate_noise_grid_does_not_mutate_inputs(request, source_point_4326, obstacles_fixture):
    obstacles = request.getfixturevalue(obstacles_fixture)
    sources_before = source_point_4326.copy()
    obstacles_before = obstacles.copy()

    result = simulate_noise_grid(source_point_4326, obstacles, 60, 2000, target_noise_db=50, db_sim_step=5)

    assert_geodataframe_equal(source_point_4326, sources_before)
    assert_geodataframe_equal(obstacles, obstacles_before)
    assert not result.empty
    assert result.crs == sources_before.crs
