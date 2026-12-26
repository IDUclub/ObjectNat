import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from objectnat import TreeSettings, get_building_heights, get_facade_daylight, load_example

CRS = 32636
X0, Y0 = 344_000, 6_648_000


def scene(*boxes):
    shapes = [box(X0 + a, Y0 + b, X0 + c, Y0 + d) for (a, b, c, d), _ in boxes]
    return gpd.GeoDataFrame({"height": [float(h) for _, h in boxes]}, geometry=shapes, crs=CRS)


def middle_of_south_wall(points):
    south = points[(points["facade_azimuth"] - 180).abs() < 5]
    return south.loc[south.distance(Point(X0, Y0)).idxmin()]


def test_free_wall_sees_the_whole_half_of_the_sky():
    points = get_facade_daylight(scene(((-10, 0, 10, 10), 15)))
    assert points["sky_component"].to_numpy() == pytest.approx(39.61, abs=0.01)
    assert points["facing_distance"].isna().all()
    assert (points["obstruction_angle"] == 0).all()
    assert sorted(points["floor"].unique()) == [1, 2, 3, 4, 5]


def test_long_building_at_25_degrees_leaves_27_percent():
    # BRE BR 209: an endless obstruction at 25 degrees corresponds to a sky component of about 27 %
    height = 1.2 + 20 * np.tan(np.radians(25))
    houses = scene(((-10, 0, 10, 10), 3), ((-3000, -30, 3000, -20.1), height))
    point = middle_of_south_wall(get_facade_daylight(houses, territory=houses.geometry.iloc[0]))
    assert point["facing_distance"] == pytest.approx(20, abs=1e-6)
    assert point["obstruction_angle"] == pytest.approx(25, abs=1e-6)
    assert point["sky_component"] == pytest.approx(27.2, abs=0.5)


def test_sky_component_against_a_direct_integral():
    houses = scene(((-10, 0, 10, 10), 3), ((-8, -20, 5, -12), 14), ((9, -40, 30, -25), 30))
    point = middle_of_south_wall(get_facade_daylight(houses, territory=houses.geometry.iloc[0]))
    x, y = point.geometry.x - X0, point.geometry.y - Y0
    azimuth, elevation = np.meshgrid(
        np.radians(np.arange(-89.75, 90, 0.5)), np.radians(np.arange(0.25, 90, 0.5)), indexing="ij"
    )
    clear = np.ones(azimuth.shape, bool)
    for (a, b, c, d), top in (((-8, -20, 5, -12), 14), ((9, -40, 30, -25), 30)):
        with np.errstate(divide="ignore", invalid="ignore"):
            dx, dy = np.sin(azimuth), -np.cos(azimuth)
            near_x, far_x = np.sort([(a - x) / dx, (c - x) / dx], axis=0)
            near_y, far_y = np.sort([(b - y) / dy, (d - y) / dy], axis=0)
        near, far = np.maximum(near_x, near_y), np.minimum(far_x, far_y)
        clear &= ~((near < far) & (far > 0) & (np.tan(elevation) * near < top - 1.2))
    light = np.cos(elevation) ** 2 * np.cos(azimuth) * (1 + 2 * np.sin(elevation))
    assert point["sky_component"] == pytest.approx(39.61 * (light * clear).sum() / light.sum(), abs=0.4)


def test_upper_floors_look_over_the_building_opposite():
    houses = scene(((-10, 0, 10, 10), 30), ((-50, -30, 50, -15.1), 9), ((-50, -70, 50, -50.1), 21))
    points = get_facade_daylight(houses, territory=houses.geometry.iloc[0])
    south = points[(points["facade_azimuth"] - 180).abs() < 5].groupby("floor").first()
    assert south.loc[1:3, "facing_distance"].to_numpy() == pytest.approx(15)
    assert south.loc[4:7, "facing_distance"].to_numpy() == pytest.approx(50)
    assert south.loc[8:, "facing_distance"].isna().all()
    assert south["sky_component"].is_monotonic_increasing
    # the higher of two angles, not that of the nearest wall
    assert south.loc[3, "obstruction_angle"] == pytest.approx(np.degrees(np.arctan((21 - 7.2) / 50)))


def test_courtyard_and_trees():
    yard = gpd.GeoDataFrame(
        {"height": [15.0]},
        geometry=[box(X0 - 20, Y0 - 20, X0 + 20, Y0 + 20) - box(X0 - 5, Y0 - 5, X0 + 5, Y0 + 5)],
        crs=CRS,
    )
    points = get_facade_daylight(yard, floors=[1])
    inside = points.distance(Point(X0, Y0)) < 8
    assert points.loc[inside, "facing_distance"].to_numpy() == pytest.approx(9.9)
    assert points.loc[inside, "sky_component"].max() < 15 < points.loc[~inside, "sky_component"].min()

    row = gpd.GeoDataFrame(geometry=[Point(X0 + x, Y0 - 28) for x in range(-20, 21, 5)], crs=CRS)
    summer = get_facade_daylight(yard, floors=[1], trees=row)
    winter = get_facade_daylight(yard, floors=[1], trees=row, leaves=False)
    assert summer["sky_component_no_trees"].to_numpy() == pytest.approx(points["sky_component"].to_numpy())
    south = summer.distance(Point(X0, Y0 - 20)) < 5
    assert (summer.loc[south, "sky_component"] < winter.loc[south, "sky_component"]).all()
    assert (winter.loc[south, "sky_component"] < points.loc[south, "sky_component"]).all()
    assert summer.attrs["trees"] == 9


def test_building_details_and_terrain():
    houses = scene(((-10, 0, 10, 10), 12), ((-50, -30, 50, -15.1), 9))
    plain = get_facade_daylight(houses, territory=houses.geometry.iloc[0])
    detailed = get_facade_daylight(houses, territory=houses.geometry.iloc[0], building_details=True)
    assert "part" in detailed
    a = plain.groupby("floor")["sky_component"].mean()
    assert detailed.groupby("floor")["sky_component"].mean().to_numpy() == pytest.approx(a.to_numpy(), abs=0.3)
    heights = np.zeros((40, 40))
    heights[21:] = 5.0  # the ground south of y = -10 is 5 m higher
    terrain = (heights, (10.0, 0.0, X0 - 200, 0.0, -10.0, Y0 + 200), CRS)
    raised = get_facade_daylight(houses, territory=houses.geometry.iloc[0], terrain=terrain)
    assert middle_of_south_wall(raised)["sky_component"] < middle_of_south_wall(plain)["sky_component"]


def test_example_district_and_bad_arguments():
    buildings = get_building_heights(load_example("buildings"), storeys_column="storeys_count")
    block = buildings.geometry.iloc[0].centroid.buffer(150)
    points = get_facade_daylight(buildings, territory=block, floors=[1])
    assert points["sky_component"].between(0, 39.62).all()
    assert points.crs == buildings.crs and set(points["building"]) <= set(buildings.index)
    with pytest.raises(ValueError, match="facing_range"):
        get_facade_daylight(buildings, facing_range=0)


def test_nothing_to_calculate_and_tree_settings():
    houses = scene(((-10, 0, 10, 10), 6))
    empty = get_facade_daylight(houses, territory=box(X0 + 500, Y0, X0 + 600, Y0 + 100))
    assert empty.empty and {"sky_component", "facing_distance", "obstruction_angle"} <= set(empty)
    assert get_facade_daylight(houses.iloc[:0]).empty
    tree = gpd.GeoDataFrame(geometry=[Point(X0, Y0 - 6)], crs=CRS)
    dense, thin = (
        get_facade_daylight(houses, trees=tree, tree_settings=TreeSettings(transmittance=(share, share)))
        for share in (0.05, 0.9)
    )
    assert middle_of_south_wall(dense)["sky_component"] < middle_of_south_wall(thin)["sky_component"]
