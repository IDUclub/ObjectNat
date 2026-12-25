"""Offline tests for raster and point contouring."""

from itertools import combinations

import geopandas as gpd
import numpy as np
import pytest
import shapely
from numpy.testing import assert_allclose

from objectnat import Raster, get_class_polygons, get_isolines, get_isopolygons, get_slope_aspect, rasterize
from objectnat.methods.utils.raster import grid_attrs


def _raster(values, dx=1, dy=1, crs="EPSG:3857"):
    values = np.asarray(values)
    return Raster(values, (dx, 0, 0, 0, -dy, dy * len(values)), crs)


def _partition(bands, domain):
    assert bands.is_valid.all()
    assert shapely.area(bands.geometry.array).sum() == pytest.approx(domain.area, rel=1e-9)
    assert bands.geometry.union_all().symmetric_difference(domain).area <= domain.area * 1e-9
    for first, second in combinations(bands.geometry, 2):
        assert first.intersection(second).area == pytest.approx(0, abs=1e-10)


def test_plane_rectangular_cells_and_steps():
    raster = _raster(np.tile([0, 1, 2, 3], (4, 1)), dx=2, dy=3)
    lines = get_isolines(raster, step=1, base=0.5)
    assert lines.level.tolist() == [0.5, 1.5, 2.5]
    for x, line in zip([2, 4, 6], lines.geometry):
        assert line.equals(shapely.LineString([(x, 0), (x, 12)]))
    bands = get_isopolygons(raster, step=1, base=0.5)
    assert bands.lower.tolist() == [-0.5, 0.5, 1.5, 2.5]
    assert_allclose(bands.area, 24.0)
    _partition(bands, shapely.box(0, 0, 8, 12))


def test_paraboloid_rings_and_hole():
    y, x = np.mgrid[-10:11, -10:11]
    raster = _raster(x**2 + y**2)
    lines = get_isolines(raster, levels=[14, 42])
    for level, line in zip(lines.level, lines.geometry):
        assert line.is_ring
        coords = shapely.get_coordinates(line) - [10.5, 10.5]
        np.testing.assert_allclose(np.linalg.norm(coords, axis=1), np.sqrt(level), atol=0.1)
    bands = get_isopolygons(raster, levels=[14, 42])
    _partition(bands, shapely.box(0, 0, 21, 21))
    assert bands.lower.iloc[0] == -np.inf
    assert bands.upper.iloc[-1] == np.inf
    for polygon in bands.geometry.iloc[1:]:
        assert polygon.exterior.is_ccw
        assert len(polygon.interiors) == 1
        assert not polygon.interiors[0].is_ccw


def test_saddle_is_decided_by_mean():
    raster = _raster([[4, 0], [0, 2]])
    bands = get_isopolygons(raster, levels=[1.25, 1.75])
    _partition(bands, shapely.box(0, 0, 2, 2))
    below_mean = get_isopolygons(raster, levels=[1.25]).geometry.iloc[-1]
    above_mean = get_isopolygons(raster, levels=[1.75]).geometry.iloc[-1]
    assert below_mean.geom_type == "Polygon"
    assert above_mean.geom_type == "MultiPolygon"


def test_exact_level_plateau_and_ridge():
    plateau = _raster([[0, 1, 1, 0]] * 3)
    bands = get_isopolygons(plateau, levels=[0, 1, 2])
    assert bands.lower.tolist() == [0, 1]
    assert_allclose(bands.area, [9, 3])
    _partition(bands, shapely.box(0, 0, 4, 3))
    ridge = _raster([[0, 1, 0]] * 3)
    assert get_isolines(ridge, levels=[1]).geometry.iloc[0].equals(shapely.LineString([(1.5, 0), (1.5, 3)]))
    assert get_isopolygons(ridge, levels=[1]).lower.tolist() == [-np.inf]


def test_missing_hole_border_and_smoothing():
    values = np.tile(np.arange(6.0), (5, 1))
    values[0, :2] = np.nan
    values[2, 2] = np.nan
    raster = _raster(values)
    domain = shapely.box(0, 0, 6, 5).difference(shapely.box(0, 4, 2, 5)).difference(shapely.box(2, 2, 3, 3))
    line = get_isolines(raster, levels=[2]).geometry.iloc[0]
    assert line.intersection(shapely.box(2, 2, 3, 3)).length == 0
    for smooth in [0, 0.8]:
        _partition(get_isopolygons(raster, levels=np.arange(5) + 0.5, smooth=smooth), domain)
    np.testing.assert_array_equal(raster.values, values)


def test_flat_segment_next_to_missing_cell():
    # A threshold equal to both end samples can trace half an edge in an adjacent quarter.
    values = [[1, np.nan, 5, 3], [0, 1, np.nan, 0], [-1, 1, -1, -2]]
    raster = _raster(values)
    domain = get_class_polygons(_raster(np.where(np.isfinite(values), 1, np.nan))).geometry.iloc[0]
    _partition(get_isopolygons(raster, levels=[0, 1, 1.25, 2.5]), domain)


def test_constant_and_empty_rasters():
    raster = _raster([[2, 2]])
    assert get_isolines(raster, levels=[1, 2, 3]).empty
    bands = get_isopolygons(raster, levels=[1, 2, 3])
    assert list(zip(bands.lower, bands.upper)) == [(2, 3)]
    assert bands.area.iloc[0] == 2
    assert get_isopolygons(raster, step=1).area.iloc[0] == 2
    missing = _raster([[np.nan]])
    assert get_isolines(missing, step=1).empty
    assert get_isopolygons(missing, levels=[0]).empty
    assert get_class_polygons(missing).empty


@pytest.mark.parametrize("values", [[[0, 1, 2]], [[0], [1], [2]]])
def test_single_row_or_column(values):
    raster = _raster(values)
    lines = get_isolines(raster, levels=[0.5, 1.5])
    assert_allclose(lines.length, [1, 1])
    assert_allclose(get_isopolygons(raster, levels=[0.5, 1.5]).area, [1, 1, 1])


def test_scattered_points():
    points = gpd.GeoDataFrame(
        {"z": [0, 4, 2, 1.25, np.nan]},
        geometry=gpd.points_from_xy([0, 4, 2, 1.25, 100], [0, 0, 4, 1, 100]),
        crs=4326,
    )
    line = get_isolines(points, column="z", levels=[1]).geometry.iloc[0]
    assert line.equals(shapely.LineString([(1, 0), (1, 2)]))
    hull = shapely.Polygon([(0, 0), (4, 0), (2, 4)])
    bands = get_isopolygons(points, column="z", levels=[1, 2, 3])
    assert bands.crs == points.crs
    _partition(bands, hull)
    assert get_isolines(points, column="z", levels=[4]).empty


def test_scattered_bands_with_touching_rings():
    rng = np.random.default_rng(10)
    x, y = rng.uniform(-100, 100, (2, 60))
    z = rng.integers(-3, 4, 60)
    points = gpd.GeoDataFrame({"z": z}, geometry=gpd.points_from_xy(x, y), crs=3857)
    bands = get_isopolygons(points, column="z", levels=np.arange(-3, 4, 0.25))
    _partition(bands, points.geometry.union_all().convex_hull)


def test_classes_preserve_integer_values_and_rectangular_outlines():
    codes = np.arange(300, dtype=np.int64) + 2**55
    raster = _raster(codes.reshape(15, 20), dx=2, dy=3)
    result = get_class_polygons(raster)
    np.testing.assert_array_equal(result.value, codes)
    assert_allclose(result.area, 6)
    assert result.geometry.iloc[0].equals(shapely.box(0, 42, 2, 45))
    _partition(result, shapely.box(0, 0, 40, 45))


def test_classes_preserve_names_and_skip_nan():
    classes = get_class_polygons(([["grass", np.nan, "water"]], (1, 0, 0, 0, -1, 1), 3857))
    assert classes.value.tolist() == ["grass", "water"]
    assert_allclose(classes.area, [1, 1])


def test_mask_and_minimum_component_sizes():
    raster = _raster([[0, 1, 2, 1, 0]] * 3)
    mask = gpd.GeoSeries([shapely.box(0.75, 0, 4, 1), shapely.box(1, 1, 4, 3)], crs=raster.crs)
    assert get_isolines(raster, levels=[0.5], mask=mask, min_length=3.1).empty
    bands = get_isopolygons(raster, levels=[0.5, 1.5], mask=mask)
    _partition(bands, mask.union_all())
    assert get_isopolygons(raster, levels=[0.5], mask=mask, min_area=2).lower.tolist() == [0.5]
    classes = get_class_polygons(raster, mask=mask, min_area=0.5)
    assert classes.value.tolist() == [1, 2]
    assert_allclose(classes.area, [6, 3])


@pytest.mark.parametrize("discrete", [False, True])
def test_random_noise_partition(discrete):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(12, 15))
    if discrete:
        values = np.round(values * 2)
    values[rng.random(values.shape) < 0.2] = np.nan
    raster = _raster(values, dx=2, dy=3)
    domain = get_class_polygons(raster._replace(values=np.where(np.isfinite(values), 1, np.nan))).geometry.iloc[0]
    _partition(get_isopolygons(raster, levels=np.arange(-4, 5, 0.25)), domain)


@pytest.mark.parametrize("direction", np.arange(0, 360, 45))
def test_horn_tilted_plane(direction):
    row, col = np.mgrid[:5, :7]
    rad = np.deg2rad(direction)
    east, north = np.round(np.sin(rad), 12), np.round(np.cos(rad), 12)
    z = -east * 2 * col + north * 3 * row
    z[1, 3] = np.nan
    raster = _raster(z, dx=2, dy=3)
    slope, aspect = get_slope_aspect(raster)
    assert slope.transform == aspect.transform == raster.transform
    assert slope.crs == raster.crs
    valid = np.isfinite(z)
    assert_allclose(slope.values[valid], 45)
    offset = (aspect.values[valid] - direction + 180) % 360 - 180
    assert_allclose(offset, 0, atol=1e-10)
    assert np.isnan(aspect.values[~valid]).all()
    assert np.isnan(slope.values[~valid]).all()


def test_horn_flat_and_projected_units():
    slope, aspect = get_slope_aspect(_raster([[3, 3], [3, 3]]))
    assert_allclose(slope.values, 0)
    assert np.isnan(aspect.values).all()
    slope, _ = get_slope_aspect(_raster([[0, 0.3048006096012192]], crs="EPSG:2263"))
    assert_allclose(slope.values, 45)


def test_rasterize_and_grid_points():
    points = gpd.GeoDataFrame(
        {"z": [1, 2, 3, 4], "class": ["a", "b", None, "a"]},
        geometry=gpd.points_from_xy([5, 15, 5, 15], [5, 5, 15, 15]),
        crs=3857,
        index=[10, 20, 30, 40],
    )
    points.attrs = grid_attrs(3857, 10, (5, 5))
    raster = rasterize(points, "z")
    raster_lines = get_isolines(raster, levels=[2.5])
    point_lines = get_isolines(points, column="z", levels=[2.5])
    assert raster_lines.geometry.iloc[0].equals(point_lines.geometry.iloc[0])
    result = get_class_polygons(points, column="class")
    assert result.value.tolist() == ["a", "b"]
    assert_allclose(result.area, [200, 100])
    assert get_isolines(points.to_crs(4326), column="z", levels=[2.5]).crs == "EPSG:4326"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"step": 1, "levels": [1]},
        {"levels": [np.inf]},
        {"levels": []},
        {"step": 0},
        {"step": -1},
        {"step": 1, "base": np.nan},
        {"step": 1, "smooth": -2},
        {"step": 1, "min_length": np.nan},
        {"step": 1, "mask": shapely.Point(0, 0)},
        {"step": 1, "column": "z"},
    ],
)
def test_argument_errors(kwargs):
    with pytest.raises(ValueError):
        get_isolines(_raster([[0, 2]]), **kwargs)


def test_unsupported_inputs():
    with pytest.raises(ValueError, match="rotated"):
        get_isopolygons(([[1]], (1, 0.1, 0, 0, -1, 1), 3857), levels=[1])
    points = gpd.GeoDataFrame({"z": [1, 2, 3]}, geometry=gpd.points_from_xy([0, 1, 2], [0, 0, 0]), crs=3857)
    with pytest.raises(ValueError, match="column"):
        get_isolines(points, step=1)
    with pytest.raises(ValueError, match="smooth"):
        get_isolines(points, column="z", step=1, smooth=1)
    with pytest.raises(ValueError, match="two-dimensional"):
        get_isopolygons(points, column="z", step=1)
    with pytest.raises(ValueError, match="grid record"):
        get_class_polygons(points, column="z")


@pytest.mark.parametrize("use_series", [False, True])
def test_mask_and_point_layer_normalization(use_series):
    points = gpd.GeoDataFrame(
        {"z": [0, 2, 0, 2, 0]},
        geometry=[shapely.Point(0, 0), shapely.Point(2, 0), shapely.Point(0, 2), shapely.Point(2, 2), None],
        crs=3857,
        index=["a", "a", "b", "b", "c"],
    ).rename_geometry("location")
    polygon = shapely.box(0, 0, 2, 1)
    mask = gpd.GeoSeries([polygon], crs=3857) if use_series else polygon
    line = get_isolines(points, column="z", levels=[1], mask=mask)
    assert line.length.iloc[0] == pytest.approx(1)
    empty = get_isolines(points, column="z", levels=[1], mask=shapely.box(10, 10, 11, 11))
    assert empty.empty and empty.crs == points.crs
    assert set(empty) == {"level", "geometry"}
    with pytest.raises(ValueError, match="data .*must have a CRS"):
        get_isolines(points.set_crs(None, allow_override=True), column="z", levels=[1])
    with pytest.raises(ValueError, match="data must contain non-empty points"):
        get_isolines(points.iloc[-1:], column="z", levels=[1])


@pytest.mark.parametrize("form", ["raster", "tuple", "polygons", "path"])
def test_slope_aspect_terrain_forms(form, tmp_path):
    terrain = Raster(np.ones((7, 7)), (0.001, 0, 30, 0, -0.001, 60), 4326)
    if form == "tuple":
        terrain = tuple(terrain)
    elif form == "polygons":
        terrain = gpd.GeoDataFrame(
            {"height": [1]}, geometry=[shapely.box(500000, 6600000, 500020, 6600020)], crs=32636
        ).rename_geometry("footprint")
    elif form == "path":
        pytest.importorskip("rasterio")
        path = tmp_path / "terrain.tif"
        terrain.to_geotiff(path)
        terrain = path
    slope, aspect = get_slope_aspect(terrain)
    assert slope.crs.is_projected
    assert np.isfinite(slope.values).any()
    assert_allclose(slope.values[np.isfinite(slope.values)], 0, atol=1e-10)
    assert np.isnan(aspect.values).all()


def test_rounding_errors_are_not_a_slope():
    noise = 100 + np.random.default_rng(1).integers(-2, 3, (9, 9)) * np.spacing(100.0)
    _, aspect = get_slope_aspect((noise, (10, 0, 0, 0, -10, 90), 32636))
    assert np.isnan(aspect.values).all()
