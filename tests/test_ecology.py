"""Ecological networks and street-level environment on small, metric scenes."""

from dataclasses import replace
from itertools import combinations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import CRS
from shapely import LineString, Point, box

from objectnat import (
    EcologicalNetwork,
    EnvironmentField,
    NetworkScale,
    Raster,
    get_ecological_network,
    get_environment_field,
    get_housing_environment,
    get_problem_areas,
    load_example,
)
from objectnat.methods.ecology._axes import bank_axes, join_water_axes
from objectnat.methods.ecology._elements import massifs
from objectnat.methods.ecology._routes import LinkNetwork, _axis_end, end_links

CRS_UTM = CRS.from_epsg(32636)
X0, Y0 = 350_000, 6_650_000
DISTRICT = replace(NetworkScale.district(), massif_ha=0.4, massif_width=30, loop_max=0)


def _box(west, south, east, north):
    return box(X0 + west, Y0 + south, X0 + east, Y0 + north)


def _point(x, y):
    return Point(X0 + x, Y0 + y)


def _line(*xy):
    return LineString([(X0 + x, Y0 + y) for x, y in xy])


def _layer(*geometries, **tags):
    return gpd.GeoDataFrame(tags, geometry=list(geometries), crs=CRS_UTM)


def _parks():
    return _layer(_box(30, 60, 120, 180), _box(390, 60, 480, 180), leisure=["park", "park"])


def _values_at(raster, x, y):
    a, _, west, _, e, north = raster.transform
    return raster.values[int((Y0 + y - north) // e), int((X0 + x - west) // a)]


def _field_scene():
    territory = _layer(_box(0, 0, 260, 140))
    greenery = _layer(_box(20, 40, 60, 100), leisure=["park"])
    buildings = _layer(
        _box(75, 15, 85, 125),
        _box(230, 105, 250, 125),
        building=["apartments", "house"],
        **{"building:levels": [12, 1]},
    )
    streets = _layer(_line((210, -100), (210, 240)), highway=["primary"])
    return territory, greenery, buildings, streets


@pytest.fixture(scope="module")
def environment():
    return get_environment_field(*_field_scene(), max_workers=1)


@pytest.fixture(scope="module")
def housing_scene():
    transform = (10, 0, X0, 0, -10, Y0 + 100)
    scores = np.repeat([-0.8, -0.1, -1.0, 0.8], 12)
    green_view = np.repeat([0.003, 0.055, 0.0, 0.2], 12)
    noise = np.repeat([0.0, 0.8, 0.9, 0.0], 12)
    field = EnvironmentField(
        *(Raster(np.tile(row, (10, 1)), transform, CRS_UTM) for row in (scores, green_view, noise, np.ones(48)))
    )
    buildings = _layer(
        *(_box(x - 5, 45, x + 5, 55) for x in (55, 175, 295, 415, 445, 465)),
        building=["apartments", "house", "yes", "residential", "office", "yes"],
        floor_space=[205, "315", 415, 525, 0, None],
        **{"building:levels": ["2", None, None, "5", "6", None], "height": [None, None, "12 m", None, None, None]},
    )
    return field, buildings


@pytest.fixture(scope="module")
def homes(housing_scene):
    return get_housing_environment(*housing_scene)


@pytest.mark.parametrize("epsg", [32636, 4326])
def test_network_layers(epsg):
    territory = _layer(_box(0, 0, 510, 240)).to_crs(epsg)
    greenery = _parks().to_crs(4326 if epsg == 32636 else 32636)
    result = get_ecological_network(territory, greenery, scale=DISTRICT)
    assert isinstance(result, EcologicalNetwork)
    assert result.scale == DISTRICT
    elements, corridors, background = result.elements, result.corridors, result.background
    assert all(layer.crs == territory.crs for layer in (elements, corridors, background))
    assert set(elements.columns) == {"kind", "area_ha", "level", "geometry"}
    assert {
        "link",
        "start",
        "end",
        "kind",
        "state",
        "level",
        "loop",
        "green",
        "green_min",
        "water",
        "along_water",
        "built",
    } <= set(corridors.columns)
    assert set(background.columns) == {"kind", "geometry"}
    assert elements.kind.tolist() == ["core", "core"]
    assert elements.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    assert corridors.kind.eq("corridor").all() and corridors.geom_type.eq("LineString").all()
    assert corridors.link.nunique() == 1
    assert set(corridors.start) | set(corridors.end) == set(elements.index)
    assert corridors.start.ne(corridors.end).all()
    assert set(corridors.state) <= {"holds", "weak", "broken"}
    assert set(result.summary) == {
        "cores",
        "core_ha",
        "nodes",
        "corridors",
        "axes",
        "cross_links",
        "holds_km",
        "weak_km",
        "broken_km",
        "homes_near_cores",
        "homes_near_elements",
        "homes_near_network",
        "homes_near_network_without_cross_links",
    }
    assert result.summary["cores"] == 2 and result.summary["corridors"] == 1
    assert result.summary["core_ha"] == pytest.approx(elements.area_ha.sum())


@pytest.mark.parametrize("green,state", [(True, "holds"), (False, "broken")])
def test_corridor_state(green, state):
    parks = _parks()
    if green:
        parks.loc[2, ["geometry", "leisure"]] = [_box(110, 50, 400, 190), "meadow"]
    territory = _layer(_box(0, 0, 510, 240))
    result = get_ecological_network(territory, parks, scale=DISTRICT)
    assert result.summary["cores"] == 2
    assert set(result.corridors.state) == {state}
    assert result.summary[f"{state}_km"] > 0


def test_trees_draw_corridor_but_make_no_park():
    rows = [_line((120, y), (390, y)) for y in range(66, 98, 8)]
    trees = _layer(*rows, *(_point(x, 98) for x in range(124, 390, 8)))
    scene = _layer(_box(0, 0, 510, 240)), _parks()
    bare, lined = (get_ecological_network(*scene, trees=given, scale=DISTRICT) for given in (None, trees))
    assert lined.elements.geometry.geom_equals(bare.elements.geometry).all()
    assert set(bare.corridors.state) == {"broken"}
    assert "broken" not in set(lined.corridors.state)
    assert lined.corridors.green.max() > 0.4
    assert lined.corridors.union_all().distance(_point(255, 82)) <= 16


def test_corridor_avoids_courtyard():
    parks = _layer(_box(15, 105, 105, 215), _box(405, 105, 495, 215), leisure=["park", "park"])
    courtyard = _box(150, 130, 360, 180)
    parks.loc[2, "geometry"] = courtyard
    buildings = _layer(_box(135, 95, 375, 125), _box(135, 185, 375, 215))
    street = _line((90, 105), (135, 65), (375, 65), (420, 105))
    result = get_ecological_network(
        _layer(_box(0, 0, 510, 260)),
        parks,
        buildings=buildings,
        streets=_layer(street, highway=["residential"]),
        scale=DISTRICT,
    )
    assert result.summary["corridors"] == 1
    route = result.corridors.geometry.union_all()
    assert not route.intersects(courtyard)
    middle = route.intersection(_box(155, 0, 355, 260))
    assert middle.length >= 200
    assert street.buffer(DISTRICT.routing_cell * 1.5).covers(middle)


@pytest.mark.parametrize("street_y,expected", [(30, 0), (100, 1)])
def test_garden_node_needs_street(street_y, expected):
    garden = _box(120, 110, 180, 170)
    buildings = _layer(_box(100, 110, 115, 175), _box(185, 110, 200, 175), building=["apartments", "apartments"])
    scale = replace(DISTRICT, massif_ha=2, node_ha=0.05, node_width=10, node_homes=100, node_reach=100, texture=200)
    result = get_ecological_network(
        _layer(_box(0, 0, 300, 280)),
        _layer(garden, leisure=["garden"]),
        buildings=buildings,
        streets=_layer(_line((20, street_y), (280, street_y)), highway=["residential"]),
        scale=scale,
    )
    assert result.summary["nodes"] == expected
    assert result.elements.kind.tolist() == ["node"] * expected
    if expected:
        assert garden.intersects(result.elements.geometry.iloc[0])


def test_straight_street_beats_equal_length_zigzag():
    straight = _line((80, 45), (430, 45))
    zigzag = _line((115, 225), (185, 277.5), (255, 225), (325, 277.5), (395, 225))
    assert zigzag.length == pytest.approx(straight.length)
    parks = _layer(_box(15, 15, 120, 245), _box(390, 15, 495, 245), leisure=["park", "park"])
    for street in (straight, zigzag):
        parks.loc[len(parks), "geometry"] = street.buffer(20)
    result = get_ecological_network(
        _layer(_box(0, 0, 510, 380)),
        parks,
        streets=_layer(straight, zigzag, highway=["residential", "residential"]),
        scale=DISTRICT,
    )
    assert result.summary["corridors"] == 1
    middle = result.corridors.geometry.union_all().intersection(_box(150, 0, 360, 380))
    assert middle.length >= 210
    assert straight.buffer(25).covers(middle)


def test_corridor_rounds_corners():
    street = _line((65, 70), (65, 235), (265, 235))
    parks = _layer(_box(15, 15, 105, 105), _box(220, 190, 310, 280), street.buffer(20), leisure=["park", "park", ""])
    obstacle = _box(105, 95, 195, 195)
    result = get_ecological_network(
        _layer(_box(0, 0, 325, 300)),
        parks,
        buildings=_layer(obstacle, building=["office"]),
        streets=_layer(street, highway=["residential"]),
        scale=DISTRICT,
    )
    assert result.summary["corridors"] == 1
    turns = []
    for line in result.corridors.geometry:
        steps = np.diff(np.asarray(line.coords), axis=0)
        headings = np.arctan2(steps[:, 1], steps[:, 0])
        turns.extend(np.abs((np.diff(headings) + np.pi) % (2 * np.pi) - np.pi))
    assert sum(np.degrees(turns)) > 60
    assert max(np.degrees(turns)) <= 61


def test_network_inherits_city_level():
    territory = _layer(_box(0, 0, 510, 240))
    city = replace(NetworkScale.city(), cell_size=5, massif_ha=0.4, massif_width=30, band=90, loop_max=0)
    parent = get_ecological_network(territory, _parks(), scale=city)
    result = get_ecological_network(territory, _layer(), scale=DISTRICT, parent=parent)
    assert result.scale.level == "district"
    assert result.elements.level.tolist() == ["city", "city"]
    assert not result.corridors.empty
    assert "city" in set(result.corridors.level)
    assert result.corridors.loc[result.corridors.level == "city", "kind"].eq("axis").any()


@pytest.mark.parametrize("bend,expected", [(140, 0), (680, 1)], ids=["short-way", "long-way"])
def test_loop_measures_distance_along_axis(bend, expected):
    parks = _layer(_box(50, 30, 140, 120), _box(365, 30, 455, 120), leisure=["park", "park"])
    canal = _line((95, 75), (95, bend), (410, bend), (410, 75))
    result = get_ecological_network(
        _layer(_box(0, 0, 510, 740)),
        parks,
        waterways=_layer(canal, waterway=["canal"], name=["Canal"]),
        scale=replace(DISTRICT, canal=200, loop_max=400),
    )
    assert result.summary["axes"] == 1
    assert result.summary["corridors"] == 2 + expected
    loops = result.corridors[result.corridors.loop].dissolve(by="link")
    assert len(loops) == expected
    if expected:
        assert loops.kind.tolist() == ["corridor"]
        assert set(loops[["start", "end"]].iloc[0]) == {0, 1}


@pytest.mark.parametrize(
    "limit,open_water,expected", [(550, False, 1), (350, False, 0), (550, True, 0)], ids=["near", "far", "water"]
)
def test_dangling_axis_end(limit, open_water, expected):
    canal = _line((95, 75), (95, 650), (580, 650), (580, 75))
    result = get_ecological_network(
        _layer(_box(0, 0, 660, 740)),
        _layer(_box(535, 30, 625, 120), leisure=["park"]),
        water=_layer(_box(135, -100, 515, 515)) if open_water else None,
        waterways=_layer(canal, waterway=["canal"], name=["Canal"]),
        scale=replace(DISTRICT, canal=200, loop_max=limit),
    )
    assert result.summary["axes"] == 1
    assert result.summary["corridors"] == 1 + expected
    loops = result.corridors[result.corridors.loop].dissolve(by="link")
    assert len(loops) == expected
    if expected:
        assert loops.kind.tolist() == ["corridor"]
        assert set(loops[["start", "end"]].iloc[0]) == {-1, 0}
        assert loops.geometry.iloc[0].distance(_point(95, 75)) < DISTRICT.routing_cell
    lines = result.corridors.dissolve(by="link").geometry
    for a, b in combinations(lines, 2):
        assert a.intersection(b).length <= 2 * DISTRICT.routing_cell


def test_dangling_end_of_inherited_axis():
    territory = _layer(_box(0, 0, 660, 740))
    park = _layer(_box(535, 30, 625, 120), leisure=["park"])
    canal = _line((95, 75), (95, 650), (580, 650), (580, 75))
    parent = get_ecological_network(
        territory,
        park,
        waterways=_layer(canal, waterway=["canal"], name=["Canal"]),
        scale=replace(DISTRICT, level="city", canal=200),
    )
    result = get_ecological_network(territory, park, scale=replace(DISTRICT, loop_max=550), parent=parent)
    assert result.summary["axes"] == 1
    loops = result.corridors[result.corridors.loop].dissolve(by="link")
    assert loops.start.tolist() == [-1]
    assert loops.end.tolist() == [0]


@pytest.mark.parametrize("park", [False, True], ids=["two-facing-ends", "park-with-one-link"])
def test_one_shortcut_between_canal_arms(park):
    territory = _layer(_box(0, 0, 660, 740))
    canal = _line((95, 75), (95, 650), (265, 650), (265, 75))
    waterways = _layer(canal, waterway=["canal"], name=["Canal"])
    parks = _layer(_box(220, 30, 310, 120), leisure=["park"]) if park else _layer()
    scale = replace(DISTRICT, canal=200, band=150 if park else 60, loop_max=300)
    result = get_ecological_network(territory, parks, waterways=waterways, scale=scale)
    assert result.summary["corridors"] == 1 + park
    loops = result.corridors[result.corridors.loop].dissolve(by="link")
    assert len(loops) == 1
    assert loops.start.tolist() == [0 if park else -1]
    assert loops.end.tolist() == [-1]


def test_dangling_axis_uses_end_stretch_without_following_bank():
    scale = replace(DISTRICT, loop_max=720)
    resistance = np.ones((22, 32))
    width = resistance.shape[1]
    axis = 5 * width + np.arange(2, 28)
    park = np.array([15 * width + 10])
    network = LinkNetwork([park], [axis], resistance.shape, scale)
    label = np.full(resistance.shape, -1)
    label.ravel()[park] = 0
    links = pd.DataFrame(columns=["group_a", "group_b", "cost", "path", "tree"])
    links = end_links([axis], links, network, resistance, np.zeros(resistance.size, bool), label)
    assert len(links) == 1
    path = links.path.iloc[0]
    assert path[0] == axis[8]
    assert path[-1] == park[0]
    starts, leaves_axis = _axis_end(axis, axis[0], resistance, scale)
    np.testing.assert_array_equal(starts, axis[:9])
    assert leaves_axis(path)
    assert not leaves_axis(np.r_[axis[0], 6 * width + np.arange(2, 11)])


def test_inherited_state_pieces_merge_and_join_the_local_axis():
    territory = _layer(_box(0, 0, 330, 300))
    trunks = _layer(
        _line((45, 150), (100, 150)),
        _line((100, 150), (155, 150)),
        _line((155, 150), (210, 150)),
        link=[0, 0, 0],
        state=["holds", "weak", "broken"],
        level=["city", "city", "city"],
    )
    parent = EcologicalNetwork(_layer(level=[]), trunks, _layer(), {}, replace(DISTRICT, level="city", band=120))
    canal = _layer(_line((210, 30), (210, 270)), name=["Canal"], waterway=["canal"])
    result = get_ecological_network(
        territory, _layer(), waterways=canal, scale=replace(DISTRICT, canal=200), parent=parent
    )
    axes = result.corridors[result.corridors.kind.eq("axis")].dissolve(by="link").geometry
    assert len(axes) == 2
    inherited, local = sorted(axes, key=lambda axis: axis.distance(_point(45, 150)))
    assert inherited.length >= 145
    assert inherited.intersects(local)


@pytest.mark.parametrize("industrial", [False, True])
def test_short_water_axis_gap_respects_industry(industrial):
    scale = replace(DISTRICT, industry_run=30)
    channel = np.zeros((11, 26), dtype=bool)
    channel[5, 2:24] = True
    closed = np.zeros_like(channel)
    closed[5, 9:14] = industrial
    axes = [5 * 26 + np.arange(2, 9), 5 * 26 + np.arange(14, 24)]
    joined = join_water_axes(axes, channel, closed, scale)
    assert bool(np.intersect1d(*joined).size) is not industrial


def test_protected_reserve_becomes_core():
    nature, other = _box(45, 45, 135, 135), _box(195, 45, 285, 135)
    result = get_ecological_network(
        _layer(_box(0, 0, 330, 180)),
        _layer(),
        reserves=_layer(nature, other, protect_class=["2", "24"]),
        scale=replace(DISTRICT, reserve_ha=0.3),
    )
    assert result.elements.kind.tolist() == ["core"]
    assert result.elements.intersects(nature).all()
    assert not result.elements.intersects(other).any()


@pytest.mark.parametrize("epsg", [32636, 4326])
def test_land_cover_finds_unmapped_woods(epsg):
    wood = _box(60, 60, 160, 160)
    west, south, east, north = _layer(wood).to_crs(epsg).total_bounds
    raster = Raster(
        np.full((10, 10), 10, dtype=np.uint8),
        ((east - west) / 10, 0, west, 0, (south - north) / 10, north),
        CRS.from_epsg(epsg),
    )
    result = get_ecological_network(_layer(_box(0, 0, 220, 220)), _layer(), land_cover=raster, scale=DISTRICT)
    assert result.elements.kind.tolist() == ["core"]
    assert result.elements.geometry.iloc[0].intersection(wood).area > wood.area * 0.7


def test_network_without_greenery():
    result = get_ecological_network(_layer(_box(0, 0, 180, 180)), _layer(), scale=DISTRICT)
    assert result.elements.empty and result.corridors.empty
    assert result.summary["cores"] == result.summary["nodes"] == result.summary["corridors"] == 0
    assert result.background.empty


@pytest.mark.parametrize(
    "territory,scale,message",
    [
        (_layer(), DISTRICT, "territory is empty"),
        (_layer(_box(0, 0, 100, 100)), "block", "scale must be"),
        (_layer(_box(0, 0, 100, 100)), "region", "land_cover is required"),
        (_layer(_box(0, 0, 110_000, 110_000)), DISTRICT, "million cells"),
    ],
)
def test_invalid_network_inputs(territory, scale, message):
    with pytest.raises(ValueError, match=message):
        get_ecological_network(territory, _layer(), scale=scale)


def test_environment_grid(environment):
    assert isinstance(environment, EnvironmentField)
    for raster in environment:
        assert isinstance(raster, Raster)
        assert raster.crs == CRS_UTM
        assert raster.cell_size == 10
        assert raster.bounds == _box(0, 0, 260, 140).bounds
        assert raster.values.shape == (14, 26)
        assert np.isfinite(raster.values).all()


def test_environment_without_buildings():
    field = get_environment_field(_layer(_box(0, 0, 120, 80)), _layer(), _layer(), _layer(), max_workers=1)
    for raster in field:
        assert raster.values.shape == (8, 12)
        assert np.isnan(raster.values).all()


def test_park_scores_higher_than_primary_road(environment):
    park, road = (45, 75), (205, 75)
    assert _values_at(environment.score, *park) > _values_at(environment.score, *road)
    assert _values_at(environment.green_view, *park) > _values_at(environment.green_view, *road)


def test_building_hides_greenery(environment):
    territory, greenery, buildings, streets = _field_scene()
    open_view = get_environment_field(territory, greenery, buildings.iloc[1:], streets, max_workers=1)
    behind = 105, 75
    assert _values_at(open_view.green_view, *behind) > 0
    assert _values_at(environment.green_view, *behind) < 0.25 * _values_at(open_view.green_view, *behind)


def test_noise_drops_away_from_road(environment):
    noise = environment.noise
    assert ((0 <= noise.values) & (noise.values <= 1)).all()
    near, farther, far = (_values_at(noise, x, 75) for x in (205, 185, 145))
    assert near > farther >= far
    assert near > 0


def test_tram_line_makes_noise():
    territory = _layer(_box(0, 0, 140, 100))
    buildings = _layer(_box(10, 10, 30, 30))
    rails = _line((-80, 55), (220, 55))
    tram = get_environment_field(
        territory, _layer(), buildings, _layer(), railways=_layer(rails, railway=["tram"]), max_workers=1
    )
    rail = get_environment_field(
        territory, _layer(), buildings, _layer(), railways=_layer(rails, railway=["rail"]), max_workers=1
    )
    assert _values_at(tram.noise, 75, 55) > 0
    assert _values_at(rail.noise, 75, 55) == 0


@pytest.mark.parametrize("at_border", [False, True], ids=["open-border", "building-on-border"])
def test_environment_across_tile_border(at_border):
    buildings = [_box(-65, 15, -45, 35), _box(40, 60, 60, 80)]
    if at_border:
        buildings.append(_box(-10, 10, 10, 50))
    scene = (
        _layer(_box(-80, 0, 80, 100)),
        _layer(_box(-40, 40, 30, 80)),
        _layer(*buildings),
        _layer(_line((-180, 25), (180, 25)), highway=["primary"]),
    )
    across = get_environment_field(*scene, max_workers=1)
    shifted = [layer.set_geometry(layer.translate(xoff=200)) for layer in scene]
    away = get_environment_field(*shifted, max_workers=1)
    assert np.isfinite(across.score.values).all()
    for name in ("noise", "score", "green_view", "open_share"):
        np.testing.assert_allclose(getattr(across, name).values, getattr(away, name).values, atol=1e-5, err_msg=name)


def test_housing_causes_and_building_tags(homes):
    assert homes.crs == CRS_UTM
    assert homes.geom_type.eq("Point").all()
    assert homes.cause.tolist() == ["green", "noise", "both", ""]
    np.testing.assert_allclose(homes.floor_area, [200, 300, 400, 500])
    assert (homes.score < 0).tolist() == [True, True, True, False]


def test_housing_uses_floor_area_column(housing_scene):
    field, buildings = housing_scene
    homes = get_housing_environment(field, buildings, floor_area_column="floor_space")
    np.testing.assert_allclose(homes.floor_area, [205, 315, 415, 525])


@pytest.mark.parametrize("given_zones", [False, True])
def test_problem_areas_sum_housing(homes, given_zones):
    zones = _layer(_box(0, 0, 240, 100), _box(240, 0, 360, 100), _box(360, 0, 480, 100)) if given_zones else None
    result = get_problem_areas(homes, zones, cell_size=70, min_floor_area=0)
    assert result.crs == homes.crs
    assert result.poor_area.is_monotonic_decreasing
    assert result.floor_area.sum() == pytest.approx(homes.floor_area.sum())
    assert result.poor_area.sum() == pytest.approx(homes.loc[homes.cause != "", "floor_area"].sum())
    for cause in ("green", "noise", "both"):
        assert result[f"{cause}_area"].sum() == pytest.approx(homes.loc[homes.cause == cause, "floor_area"].sum())
    np.testing.assert_allclose(result.poor_share, result.poor_area / result.floor_area)
    if given_zones:
        assert result.cause.tolist() == ["noise", "both", ""]
    else:
        assert all(len(polygon.exterior.coords) == 7 for polygon in result.geometry)
        np.testing.assert_allclose(result.area, 70**2)


def test_problem_areas_min_floor_area(homes):
    zones = _layer(_box(0, 0, 240, 100), _box(240, 0, 360, 100), _box(360, 0, 480, 100))
    result = get_problem_areas(homes, zones, min_floor_area=450)
    assert result.floor_area.tolist() == [500, 500]
    assert result.poor_area.tolist() == [500, 0]


def test_ecology_examples():
    features = load_example("osm_features")
    land = load_example("land_cover")
    assert isinstance(features, gpd.GeoDataFrame) and isinstance(land, Raster)
    assert features.crs == land.crs == CRS_UTM
    assert {"Point", "LineString", "Polygon"} <= set(features.geom_type)
    for tag in ("leisure", "natural", "water", "building", "highway", "railway"):
        assert features[tag].notna().any()
    assert land.cell_size == 10 and land.values.ndim == 2
    assert {10, 50, 80} <= set(np.unique(land.values))
    boundary = load_example("boundary").to_crs(land.crs).union_all()
    assert box(*land.bounds).covers(boundary)


def _shore_scene(dry):
    scale = replace(NetworkScale.district(), axis_ha=1, side_ha=1)
    axes = bank_axes(~dry, np.ones(dry.shape, dtype=bool), dry.astype(float), scale)
    return [np.divmod(axis, dry.shape[1]) for axis in axes]


def test_river_has_an_axis_on_each_bank():
    dry = np.ones((90, 120), dtype=bool)
    dry[30:60] = False
    axes = _shore_scene(dry)
    assert len(axes) == 2
    assert sorted(int(np.median(y)) < 45 for y, _ in axes) == [False, True]
    for y, x in axes:
        inner = (x >= 10) & (x < 110)  # at the edge of the raster the outline of the water is cut
        assert dry[y[inner], x[inner]].all()
        assert np.ptp(x) >= 110


def test_shore_of_island_is_a_ring_of_two_axes():
    dry = np.zeros((120, 120), dtype=bool)
    dry[30:90, 30:90] = True
    axes = _shore_scene(dry)
    assert len(axes) == 2
    first, second = (set(zip(y.tolist(), x.tolist())) for y, x in axes)
    assert len(first & second) < 0.2 * min(len(first), len(second))
    y, x = np.array(sorted(first | second)).T
    for side in (y < 45, y >= 75, x < 45, x >= 75):  # no side of the island is left without an axis
        assert max(np.ptp(y[side]), np.ptp(x[side])) >= 40


@pytest.mark.parametrize("road,cores", [(False, 1), (True, 2)])
def test_giant_forest_is_cut_along_a_road(road, cores):
    scale = replace(NetworkScale.region(), massif_ha=500, massif_width=500, split_ha=5_000, calm_ha=500)
    forest, none = np.ones((200, 200), dtype=bool), np.zeros((200, 200), dtype=bool)
    roads = none.copy()
    roads[:, 100] = road
    label, ha = massifs({"wild": forest, "inside": forest, "built": none}, none, none, roads, scale, 50)
    assert len(ha) == label.max() == cores
    assert (label[:, 100] == 0).all() == road
    assert (ha <= scale.split_ha).all() == road


@pytest.mark.parametrize("use_series", [False, True])
def test_network_areas_and_normalized_layers(use_series):
    polygon = _box(0, 0, 510, 240)
    area = gpd.GeoSeries([polygon], crs=CRS_UTM) if use_series else polygon
    parks = _parks().rename_geometry("shape")
    parks.index = ["park", "park"]
    streets = _layer(_point(10, 10), _line((0, 0), (100, 0)))
    expected = get_ecological_network(area, parks, served_area=area, scale=DISTRICT, max_workers=1)
    result = get_ecological_network(area, parks, served_area=area, streets=streets, scale=DISTRICT, max_workers=2)
    assert result.corridors.equals(expected.corridors)
    assert result.elements.equals(expected.elements)
    with pytest.raises(ValueError, match="streets must have a CRS"):
        get_ecological_network(area, parks, streets=streets.set_crs(None, allow_override=True), scale=DISTRICT)


def test_empty_network_tables_have_schema_and_crs():
    result = get_ecological_network(
        _box(0, 0, 120, 80), _layer(), buildings=gpd.GeoDataFrame(geometry=[]), scale=DISTRICT, max_workers=1
    )
    assert result.elements.empty and result.corridors.empty
    assert result.elements.crs == result.corridors.crs == CRS_UTM
    assert {"kind", "area_ha", "level"}.issubset(result.elements.columns)
    assert {"link", "state", "length_m"}.issubset(result.corridors.columns)
