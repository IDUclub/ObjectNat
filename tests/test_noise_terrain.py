"""Terrain in simulate_noise_grid: what stands on it, and hills in the way of the sound."""

import geopandas as gpd
import numpy as np
import pytest
from shapely import Point, box

from objectnat import Raster, config, simulate_noise_grid

CRS = 32636
X0, Y0 = 350_000.0, 6_650_000.0
CELL, SIDE = 2.0, 151  # 300 x 300 m around the source
SOURCE = gpd.GeoDataFrame(geometry=[Point(X0, Y0)], crs=CRS)
HOUSE = gpd.GeoDataFrame({"height": [9.0]}, geometry=[box(X0 + 12, Y0 - 400, X0 + 24, Y0 + 400)], crs=CRS)
OPTIONS = dict(source_noise_db=100, geometric_mean_freq_hz=500, target_noise_db=38, cell_size=4, output="receivers")
WAVELENGTH = (331.3 + 0.606 * 20) / 500


def _terrain(height):
    """Raster of ``height(x, y)``, metres from the source."""
    at = (np.arange(SIDE) - SIDE // 2) * CELL
    x, y = np.meshgrid(at, at)
    corner = -(SIDE // 2) * CELL - CELL / 2
    return np.asarray(height(x, y), dtype=float) + 0 * x, (CELL, 0, X0 + corner, 0, CELL, Y0 + corner), CRS


def _ridge(height, middle=20, half_width=8):
    """A long ridge from south to north with even slopes."""
    return lambda x, y: height * np.clip(1 - np.abs(x - middle) / half_width, 0, None)


def _receivers(obstacles=None, **options):
    return simulate_noise_grid(SOURCE, obstacles, **{**OPTIONS, **options})


def _level(x, obstacles=None, **options):
    points = _receivers(obstacles, **options)
    near = points.distance(Point(X0 + x, Y0))
    return points.noise_level.loc[near.idxmin()] if near.min() < 0.5 else -np.inf


def _assert_same(a, b):
    assert len(a) == len(b) and a.geometry.geom_equals(b.geometry).all()
    np.testing.assert_allclose(a.noise_level, b.noise_level, atol=1e-6)


@pytest.mark.parametrize("height", [None, 9.0])
def test_flat_terrain_changes_nothing(height):
    house = gpd.GeoDataFrame({"height": [height]}, geometry=[box(X0 + 12, Y0 - 10, X0 + 24, Y0 + 10)], crs=CRS)
    _assert_same(
        _receivers(house, default_height=None),
        _receivers(house, terrain=_terrain(lambda x, y: 120), default_height=None),
    )


def test_only_height_differences_matter():
    hills = lambda x, y: 6 * np.sin(x / 15) + 4 * np.cos(y / 20)
    low = _receivers(HOUSE, terrain=_terrain(hills))
    high = _receivers(HOUSE, terrain=_terrain(lambda x, y: hills(x, y) + 500))
    _assert_same(low, high)


def test_an_even_slope_only_makes_the_way_longer():
    slope = 0.1
    level = _level(40, terrain=_terrain(lambda x, y: slope * x))
    assert _level(40) - level == pytest.approx(10 * np.log10(1 + slope**2), abs=1e-3)


def test_a_valley_takes_nothing():
    assert _level(40, terrain=_terrain(_ridge(-6))) == pytest.approx(_level(40), abs=1e-6)


def test_a_ridge_shades_like_a_wall_of_its_height():
    top = 6.0
    way = np.hypot(20, top - 0.5) + np.hypot(20, top - 1.5)
    barrier = 10 * np.log10(3 + 40 * (way - np.hypot(40, 1.0)) / WAVELENGTH)
    assert _level(40, terrain=_terrain(_ridge(top))) == pytest.approx(_level(40) - min(barrier, 20), abs=0.05)


def test_higher_ridges_are_quieter_without_a_jump_at_the_line_of_sight():
    free = _level(40)
    losses = [free - _level(40, terrain=_terrain(_ridge(top))) for top in (0.05, 0.3, 0.6, 0.95, 1.05, 2, 4)]
    assert losses == sorted(losses)
    assert losses[0] < 0.1
    assert losses[3] == pytest.approx(losses[4], abs=1.0)


def test_houses_stand_on_the_ground():
    house = HOUSE.assign(height=2.0)
    under_it = lambda z: _terrain(lambda x, y: np.where((x > 8) & (x < 28), z, 0))
    free, on_flat = _level(40), _level(40, house)
    assert _level(40, house, terrain=under_it(-15)) == pytest.approx(free, abs=0.05)
    assert _level(40, house, terrain=under_it(2)) < on_flat - 1 < free - 1
    # without heights nothing gets over the house, wherever it stands
    assert _level(40, house.drop(columns="height"), terrain=under_it(-15), default_height=None) == -np.inf


def test_a_ridge_is_in_the_way_of_reflections_too():
    # the wall is behind the source, the ridge in front of it: both the direct and the reflected sound cross it
    wall = gpd.GeoDataFrame({"height": [20.0]}, geometry=[box(X0 - 20, Y0 - 100, X0 - 10, Y0 + 100)], crs=CRS)
    options = dict(reflections=1, terrain=_terrain(_ridge(6)))
    direct = _level(40, wall, **{**options, "reflections": False})
    both = _level(40, wall, **options)
    open_gain = _level(40, wall, reflections=1) - _level(40)
    assert 0 < both - direct < 3
    assert both < _level(40) + open_gain - 10


def test_a_ridge_is_in_the_way_around_a_corner():
    house = gpd.GeoDataFrame(geometry=[box(X0 + 12, Y0 - 60, X0 + 16, Y0 + 6)], crs=CRS)
    ridge = _terrain(_ridge(8, middle=30))
    assert _level(52, house, terrain=ridge, default_height=None) < _level(52, house, default_height=None) - 8


def test_terrain_of_polygons_in_another_crs():
    hill = gpd.GeoDataFrame(
        {"height": [0.0, 7.0]},
        geometry=[box(X0 - 200, Y0 - 200, X0 + 200, Y0 + 200), box(X0 + 15, Y0 - 150, X0 + 25, Y0 + 150)],
        crs=CRS,
    ).to_crs(4326)
    assert _level(40, terrain=hill) < _level(40) - 10
    raster_level = _level(40, terrain=Raster.from_polygons(hill, cell_size=2))
    assert raster_level < _level(40) - 10
    with pytest.warns(FutureWarning, match="Raster.from_polygons"):
        legacy = _level(40, terrain=hill.rename(columns={"height": "z"}), terrain_height_column="z", terrain_cell=2)
    assert legacy == pytest.approx(raster_level)


def test_missing_heights_and_places_outside_the_terrain(monkeypatch):
    warnings = []
    monkeypatch.setattr(config.logger, "warning", warnings.append)
    z, transform, crs = _terrain(lambda x, y: 50)
    z[60:90, 85:90] = np.nan
    points = _receivers(terrain=(z, transform, crs))
    assert any("terrain does not cover" in str(w) for w in warnings)
    _assert_same(points, _receivers())
    with pytest.raises(ValueError, match="terrain has no heights"):
        _receivers(terrain=(np.full_like(z, np.nan), transform, crs))
