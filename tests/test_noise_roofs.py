"""Sound over roofs and from the ground in simulate_noise_grid, against ISO 9613-2 worked out by hand."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import Point, box

from objectnat import simulate_noise_grid

CRS = 32636
X0, Y0 = 350_000.0, 6_650_000.0
SOURCE = gpd.GeoDataFrame(geometry=[Point(X0, Y0)], crs=CRS)
# so long that the way around its ends is too quiet to be heard
HOUSE = gpd.GeoDataFrame(
    {"height": ["9 m"], "building:levels": ["3"]}, geometry=[box(X0 + 12, Y0 - 400, X0 + 24, Y0 + 400)], crs=CRS
)
OPTIONS = dict(source_noise_db=100, geometric_mean_freq_hz=500, target_noise_db=38, cell_size=4, output="receivers")


def _level(obstacles, x, **options):
    points = simulate_noise_grid(SOURCE, obstacles, **{**OPTIONS, **options})
    near = points.distance(Point(X0 + x, Y0))
    return points.noise_level.loc[near.idxmin()] if near.min() < 0.5 else -np.inf


def test_a_long_house_is_silent_behind_without_heights_and_heard_with_them():
    free = _level(None, 40)
    assert _level(HOUSE.drop(columns=["height", "building:levels"]), 40, default_height=None) == -np.inf
    behind = _level(HOUSE, 40)
    d = np.hypot(40, 1.0)
    way = np.hypot(12, 9 - 0.5) + 12 + np.hypot(16, 9 - 1.5)
    q = (5 * (331.3 + 0.606 * 20) / 500 / 12) ** 2
    barrier = 10 * np.log10(3 + 40 * (1 + q) / (1 / 3 + q) * (way - d) / ((331.3 + 0.606 * 20) / 500))
    assert behind == pytest.approx(free - min(barrier, 25), abs=0.05)
    assert _level(HOUSE.drop(columns="height"), 40) == pytest.approx(behind)
    assert _level(HOUSE.drop(columns=["height", "building:levels"]), 40) == pytest.approx(behind)


def test_higher_houses_are_quieter_behind_and_low_ones_do_not_matter():
    levels = [_level(HOUSE.assign(height=h), 40) for h in (0.3, 2.0, 4.0, 6.0)]
    assert levels == sorted(levels, reverse=True)
    # just below the line of sight a wall still takes less than the 5 dB of the shadow boundary, a kerb nothing
    assert 0 < _level(None, 40) - levels[0] < 4.8
    assert _level(HOUSE.assign(height=0.05), 40, receiver_height=4, source_height=2) == pytest.approx(
        _level(None, 40), abs=0.05
    )


def test_unknown_height_lets_nothing_over():
    assert _level(HOUSE.assign(height=np.nan, **{"building:levels": np.nan}), 40, default_height=None) == -np.inf


def test_hard_ground_adds_three_decibels_and_soft_ground_none():
    free = _level(None, 40)
    assert _level(None, 40, ground_absorption=0.0) - free == pytest.approx(3, abs=0.01)
    assert _level(None, 40, ground_absorption=1.0) == pytest.approx(free)
    # behind a house the ground reflects on both sides of it
    over = _level(HOUSE, 40)
    assert _level(HOUSE, 40, ground_absorption=0.0) - over == pytest.approx(6, abs=0.01)
    with pytest.raises(ValueError, match="ground_absorption"):
        _level(None, 40, ground_absorption=2)


def test_heights_change_nothing_where_the_source_is_seen():
    assert _level(HOUSE, 8) == pytest.approx(
        _level(HOUSE.drop(columns=["height", "building:levels"]), 8, default_height=None)
    )


@pytest.mark.parametrize("height", [0.3, 0.8, 3.0])
@pytest.mark.parametrize("ground", [None, 0.0])
def test_low_obstacles_never_make_a_place_louder(height, ground):
    kiosk = gpd.GeoDataFrame({"height": [height]}, geometry=[box(X0 + 20, Y0 - 5, X0 + 30, Y0 + 5)], crs=CRS)
    options = {**OPTIONS, "target_noise_db": 55, "ground_absorption": ground, "reflections": False}
    free, behind = (simulate_noise_grid(SOURCE, o, **options) for o in (None, kiosk))
    joined = behind.sjoin_nearest(free, max_distance=0.1)
    assert len(joined) > 500
    assert (joined.noise_level_left <= joined.noise_level_right + 1e-6).all()


def test_many_sources_together_are_the_sum_of_each():
    # sources seen in close directions share their way over the roofs, and weak ones are looked at last
    houses = gpd.GeoDataFrame(
        {"height": [6.0, 9.0, 15.0, 12.0]},
        geometry=[box(X0 + x, Y0 + y, X0 + x + 12, Y0 + y + 30) for x, y in ((20, -40), (20, 5), (60, -20), (100, 0))],
        crs=CRS,
    )
    street = [Point(X0, Y0 + y) for y in range(-60, 61, 10)]
    options = dict(source_noise_db=80, geometric_mean_freq_hz=1000, cell_size=6, output="receivers")

    def levels(points, target):
        found = simulate_noise_grid(
            gpd.GeoDataFrame(geometry=points, crs=CRS), houses, target_noise_db=target, ground_absorption=0.5, **options
        )
        return found.set_index([found.geometry.x.round() // 6, found.geometry.y.round() // 6]).noise_level

    together = levels(street, 42)
    apart = pd.concat([10 ** (levels([p], 18) / 10) for p in street]).groupby(level=[0, 1]).sum()
    assert len(together) > 300
    difference = (together - 10 * np.log10(apart.reindex(together.index))).abs()
    assert difference.quantile(0.99) < 0.2
    assert difference.max() < 1


def test_sources_add_up_beyond_the_reach_of_each():
    # four equal sources in one place are one source 6 dB louder, up to the edge of the map
    options = dict(geometric_mean_freq_hz=500, target_noise_db=50, cell_size=4, output="receivers")
    four = simulate_noise_grid(gpd.GeoDataFrame(geometry=[Point(X0, Y0)] * 4, crs=CRS), None, 80, **options)
    one = simulate_noise_grid(SOURCE, None, 80 + 10 * np.log10(4), **options)
    assert len(four) == len(one)
    np.testing.assert_allclose(four.noise_level, one.noise_level, atol=1e-6)
