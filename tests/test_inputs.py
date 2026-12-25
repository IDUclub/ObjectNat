"""Rules shared by all methods: how tables, areas, heights and terrain are read, and arguments of ObjectNat 3."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from loguru import logger
from shapely import Point, Polygon, box

from objectnat import Raster, TreeSettings, get_building_heights
from objectnat.methods.utils.buildings import building_heights, building_storeys
from objectnat.methods.utils.inputs import legacy_arguments, read_area, read_layer
from objectnat.methods.utils.scene import sample_terrain, terrain_context

UTM = 32636
BOWTIE = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])


@pytest.fixture
def messages():
    found = []
    sink = logger.add(lambda message: found.append(message.record["message"]), level="WARNING")
    yield found
    logger.remove(sink)


@pytest.fixture
def houses():
    columns = {"height": ["15 m", None, "0"], "building:levels": ["2", 3, None], "floors": [7, 8, 9]}
    return gpd.GeoDataFrame(columns, geometry=[box(20 * i, 0, 20 * i + 10, 10) for i in range(3)], crs=UTM)


def test_read_layer_cleans_a_copy(messages):
    shapes = [box(0, 0, 1, 1), None, Point(), Point(1, 1), BOWTIE]
    table = gpd.GeoDataFrame({"n": range(5)}, geometry=shapes, crs=UTM, index=list("abcde")).rename_geometry("shape")
    before = table.copy()
    layer = read_layer(table, "buildings", crs=4326, kinds=("Polygon",))
    assert list(layer.index) == ["a", "e"] and layer.geometry.name == "geometry" and layer.crs == 4326
    assert layer.geometry.is_valid.all()
    assert layer.to_crs(UTM).area.to_numpy() == pytest.approx([1, 50], rel=1e-4)
    assert [m.split(":")[0] for m in messages] == ["buildings"] * 3
    pd.testing.assert_frame_equal(pd.DataFrame(table), pd.DataFrame(before))


@pytest.mark.parametrize("bad, error", [(gpd.GeoSeries([Point(0, 0)]), ValueError), (pd.DataFrame(), TypeError)])
def test_read_layer_names_the_parameter(bad, error):
    with pytest.raises(error, match="^sources must"):
        read_layer(bad, "sources")


@pytest.mark.parametrize("make", [lambda s: s, lambda s: s.to_frame("shape"), lambda s: s.iloc[0]])
def test_read_area_takes_every_form(make):
    area = make(gpd.GeoSeries([box(500000, 6600000, 500100, 6600100)], crs=UTM))
    assert read_area(area, "territory", shapely_crs=UTM, crs=32635).area == pytest.approx(1e4, rel=0.01)


@pytest.mark.parametrize(
    "area, error",
    [(box(0, 0, 1, 1), ValueError), (gpd.GeoSeries([Point()], crs=UTM), ValueError), ("Moscow", TypeError)],
)
def test_read_area_errors(area, error):
    with pytest.raises(error, match="^mask"):
        read_area(area, "mask")


def test_building_heights_have_one_rule(houses, messages):
    assert building_heights(houses, 9.0).tolist() == [15, 9, 9]
    assert "1 of 3 buildings" in messages[0]
    assert np.isnan(building_heights(houses, None)).tolist() == [False, False, True]
    assert building_storeys(houses).tolist() == [2, 3, 3]
    assert building_storeys(houses.drop(columns="building:levels")).tolist() == [5, 3, 3]


def test_get_building_heights(houses):
    table = get_building_heights(houses, height_column=None, storeys_column="floors", storey_height=2.5)
    assert table.height.tolist() == [17.5, 20, 22.5] and table["building:levels"].tolist() == [7, 8, 9]
    table = get_building_heights(houses, default_height=6)
    assert table.height.tolist() == [15, 9, 6] and table.height_source.tolist() == ["height", "storeys", "default"]
    with pytest.raises(ValueError, match="no column 'levels'"):
        get_building_heights(houses, storeys_column="levels")


@pytest.fixture
def slope():
    """Terrain in degrees that rises by a metre with every 0.001 degree to the north."""
    rows = np.arange(50)[::-1, None] + np.zeros(60)
    return Raster(rows, (0.001, 0.0, 30.0, 0.0, -0.001, 60.0), "EPSG:4326")


def test_terrain_in_degrees_becomes_metres(slope):
    place = gpd.GeoSeries([Point(30.03, 59.975)], crs=4326)
    crs, grid = terrain_context(place, None, slope)
    assert crs == UTM
    xy = np.column_stack([place.to_crs(crs).x, place.to_crs(crs).y])
    assert sample_terrain(grid, xy)[0] == pytest.approx(24.5, abs=0.01)


def test_raster_from_polygons(houses):
    raster = Raster.from_polygons(houses, "floors", cell_size=5)
    assert raster.values.shape == (2, 10) and raster.bounds == (0, 0, 50, 10)
    assert np.nanmax(raster.values[:, :2]) == 7 and np.isnan(raster.values[:, 2]).all()


def test_raster_from_file_reads_a_window(slope, tmp_path):
    pytest.importorskip("rasterio")
    slope.to_geotiff(tmp_path / "dem.tif")
    whole = Raster.from_file(tmp_path / "dem.tif")
    np.testing.assert_allclose(whole.values, slope.values)
    place = gpd.GeoSeries([box(30.02, 59.97, 30.03, 59.98)], crs=4326).to_crs(UTM)
    part = Raster.from_file(tmp_path / "dem.tif", territory=place)
    assert part.values.size < whole.values.size / 5
    row, col = round((60 - part.transform[5]) / 0.001), round((part.transform[2] - 30) / 0.001)
    rows, cols = part.values.shape
    np.testing.assert_allclose(part.values, whole.values[row : row + rows, col : col + cols])
    with pytest.raises(ValueError, match="does not cover"):
        Raster.from_file(tmp_path / "dem.tif", territory=box(10, 10, 11, 11))


@legacy_arguments(
    renamed={"area": "territory"}, removed=("resolution",), buildings="buildings", terrain=True, trees=True
)
def method(buildings, *, territory=None, default_height=9.0, terrain=None, tree_settings=None):
    return buildings, territory, default_height, terrain, tree_settings


def test_arguments_of_version_3_still_work(houses):
    with pytest.warns(FutureWarning) as record:
        buildings, territory, _, terrain, trees = method(
            houses,
            area="here",
            resolution=5,
            height_column=None,
            storeys_column="floors",
            terrain=houses,
            terrain_height_column="floors",
            tree_height=4,
            leaf_on=("04-01", "11-01"),
        )
    assert buildings.height.tolist() == [21, 24, 27] and territory == "here"
    assert np.nanmax(terrain.values) == 9 and trees == TreeSettings(height=4, leaf_on=("04-01", "11-01"))
    assert len(record) == 5 and all(warning.filename == __file__ for warning in record)


@pytest.mark.parametrize("arguments", [{"colour": 1}, {"area": 1, "territory": 2}])
def test_wrong_arguments_are_refused(houses, arguments):
    with pytest.raises(TypeError, match=r"^method\(\) got"):
        method(houses, **arguments)
