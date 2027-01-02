import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from scipy.optimize import brentq
from shapely import LineString, Point, Polygon, STRtree, box

from objectnat import simulate_noise_grid
from objectnat.methods.noise import noise_grid

CRS = 32636
X0, Y0 = 400_000.0, 6_600_000.0


def _source(*xy, level=70, freq=1000):
    return gpd.GeoDataFrame(
        {"source_noise_db": [level] * len(xy), "geometric_mean_freq_hz": [freq] * len(xy)},
        geometry=[Point(X0 + x, Y0 + y) for x, y in xy],
        crs=CRS,
    )


def _level_at(receivers, x, y):
    distance = receivers.distance(Point(X0 + x, Y0 + y))
    return receivers.loc[distance.idxmin(), "noise_level"]


def test_free_field_follows_the_distance_law():
    bands, receivers = simulate_noise_grid(_source((0, 0)), None, cell_size=1.0, output="both")

    assert receivers.crs == bands.crs
    assert _level_at(receivers, 10, 0) == pytest.approx(70 - 20 - 10 * 0.0052, abs=0.05)
    outer = bands.union_all().convex_hull.exterior.distance(Point(X0, Y0))
    reach = brentq(lambda r: 70 - 20 * np.log10(r) - 0.0052 * r - 40, 1, 100)
    assert outer == pytest.approx(reach, abs=1.5)
    assert bands["noise_level"].is_monotonic_decreasing


def test_two_equal_sources_add_three_db():
    _, one = simulate_noise_grid(_source((0, 0)), None, cell_size=1.0, output="both")
    _, two = simulate_noise_grid(_source((0, 0), (0, 0)), None, cell_size=1.0, output="both")
    assert _level_at(two, 20, 0) - _level_at(one, 20, 0) == pytest.approx(10 * np.log10(2), abs=1e-6)


def test_building_shadow_reflection_and_diffraction():
    building = gpd.GeoDataFrame(geometry=[box(X0 + 20, Y0 - 10, X0 + 30, Y0 + 10)], crs=CRS)
    _, direct = simulate_noise_grid(
        _source((0, 0)),
        building,
        default_height=None,
        cell_size=1.0,
        reflections=False,
        diffraction=False,
        output="both",
    )
    _, reflected = simulate_noise_grid(
        _source((0, 0)), building, default_height=None, cell_size=1.0, diffraction=False, output="both"
    )

    # nothing reaches right behind the building without diffraction
    assert direct.distance(Point(X0 + 40, Y0)).min() > 1
    # around the upper corner the shadow gets the free-field level less 5 to 20 dB (Maekawa, ISO cap)
    loud = _source((0, 0), level=90)
    silent = simulate_noise_grid(
        loud, building, default_height=None, cell_size=1.0, reflections=False, diffraction=False, output="receivers"
    )
    bent = simulate_noise_grid(
        loud, building, default_height=None, cell_size=1.0, reflections=False, output="receivers"
    )
    assert silent.distance(Point(X0 + 45, Y0 + 15)).min() > 1
    free = 90 - 20 * np.log10(np.hypot(45, 15)) - np.hypot(45, 15) * 0.0052
    assert free - 20 <= _level_at(bent, 45, 15) <= free - 10 * np.log10(3) + 0.5
    # in front of the wall the reflection makes it louder than the direct sound alone
    # (direct path 10 m, reflected path 30 m: +0.4 dB)
    assert _level_at(reflected, 10, 0) > _level_at(direct, 10, 0) + 0.3
    # no receivers inside the building
    assert not reflected.within(building.geometry.iloc[0]).any()  # facade receivers are allowed


def test_line_source_follows_the_line_law():
    road = gpd.GeoDataFrame(
        {"source_noise_db": [60], "geometric_mean_freq_hz": [1000]},
        geometry=[LineString([(X0 - 300, Y0), (X0 + 300, Y0)])],
        crs=CRS,
    )
    _, receivers = simulate_noise_grid(road, None, cell_size=1.0, source_spacing=2.0, output="both")
    near_middle = receivers[receivers.geometry.x.between(X0 - 20, X0 + 20)]
    at_10m = near_middle[(near_middle.geometry.y - Y0 - 10).abs() < 0.5]["noise_level"].mean()
    assert at_10m == pytest.approx(60 - 10 - 10 * 0.0052, abs=0.5)


def test_receivers_checked_in_blocks_give_the_same_result(monkeypatch):
    obstacles = gpd.GeoDataFrame(
        geometry=[
            box(X0 + 20, Y0 - 10, X0 + 30, Y0 + 10).difference(box(X0 + 23, Y0 - 5, X0 + 27, Y0 + 5)),
            LineString([(X0 - 20, Y0 - 10), (X0 - 20, Y0 + 10)]),
        ],
        crs=CRS,
    )
    whole = simulate_noise_grid(_source((0, 0)), obstacles, cell_size=1.0, output="receivers")
    monkeypatch.setattr(noise_grid, "RECEIVER_BLOCK", 100)
    blocks = simulate_noise_grid(_source((0, 0)), obstacles, cell_size=1.0, output="receivers")

    assert whole.geometry.geom_equals(blocks.geometry).all()
    assert (whole["noise_level"] == blocks["noise_level"]).all()
    tree = STRtree(obstacles.geometry.values)
    assert len(tree.query(blocks.geometry.values, predicate="within")[0]) == 0


@pytest.mark.parametrize("limit, warned", [(1_000, True), (10_000_000, False)])
def test_a_very_large_grid_logs_a_warning(monkeypatch, limit, warned):
    messages = []
    monkeypatch.setattr(noise_grid, "MANY_RECEIVERS", limit)
    monkeypatch.setattr(noise_grid.logger, "warning", messages.append)
    simulate_noise_grid(_source((0, 0)), None, cell_size=2.0)

    assert [("cell_size (now 2 m)" in m and "target_noise_db (now 40 dB)" in m) for m in messages] == [True] * warned


@pytest.mark.parametrize("as_series", [False, True])
def test_territory_keeps_the_full_grid_levels_from_outside_sources_and_obstacles(as_series):
    sources = _source((0, 0), (0, 4), level=85)
    wall = gpd.GeoDataFrame(geometry=[LineString([(X0 + 5, Y0 - 80), (X0 + 5, Y0 + 80)])], crs=CRS)
    territory = box(X0 + 14.5, Y0 - 9, X0 + 29, Y0 + 10)
    options = dict(cell_size=2.5, output="both", max_workers=1)
    _, full = simulate_noise_grid(sources, wall, **options)
    region = gpd.GeoSeries([territory], crs=CRS) if as_series else territory
    bands, receivers = simulate_noise_grid(sources, wall, territory=region, **options)
    assert not bands.empty and not receivers.empty
    assert bands.covered_by(territory).all()
    assert_geodataframe_equal(receivers, full[full.intersects(territory)].reset_index(drop=True))
    _, open_receivers = simulate_noise_grid(sources, territory=region, **options)
    compared = receivers.sjoin(open_receivers, predicate="intersects")
    assert len(compared) == len(receivers)
    assert (compared.noise_level_left < compared.noise_level_right).all()


@pytest.mark.parametrize(
    "geometry, diameter, thickness",
    [(Point(8, 0), None, 6), (Point(8, 0), "10 m", 10), (LineString([(8, -5), (8, 5)]), "4 m", 4)],
)
def test_tree_crowns_attenuate_sound(geometry, diameter, thickness):
    from shapely.affinity import translate

    trees = gpd.GeoDataFrame(
        {"diameter_crown": [diameter]}, geometry=[translate(geometry, X0, Y0)], crs=CRS
    ).rename_geometry("crown")
    source = _source((0, 0))
    options = dict(territory=box(X0 + 18, Y0 - 1, X0 + 22, Y0 + 1), output="receivers")
    free = simulate_noise_grid(source, **options)
    sheltered = simulate_noise_grid(source, trees=trees, **options)
    assert _level_at(free, 20, 0) - _level_at(sheltered, 20, 0) == pytest.approx(0.1 * thickness, abs=1e-6)


@pytest.mark.parametrize(
    "old_reflections, expected", [({}, 1), ({"reflections": True}, 1), ({"reflections": False}, 0)]
)
def test_legacy_grid_arguments(old_reflections, expected):
    sources = _source((0, 0))
    wall = gpd.GeoDataFrame({"elevation": ["9 m"]}, geometry=[box(X0 + 6, Y0 - 10, X0 + 8, Y0 + 10)], crs=CRS)
    with pytest.warns(FutureWarning) as caught:
        old = simulate_noise_grid(
            source_points=sources,
            obstacles=wall,
            height_column="elevation",
            grid_step=4,
            source_position_buffer_r=1,
            standard_absorb_ratio=0.2,
            reflection_n=1,
            **old_reflections,
        )
    assert len(caught) == 6
    new = simulate_noise_grid(
        sources,
        wall.rename(columns={"elevation": "height"}),
        cell_size=4,
        source_clearance=1,
        default_absorb_ratio=0.2,
        reflections=expected,
    )
    assert_geodataframe_equal(old, new)


def test_repairs_obstacles_and_accepts_renamed_geometry_and_duplicate_indexes():
    sources = _source((0, 0), (0, 4)).rename_geometry("locations")
    sources.index = ["source", "source"]
    invalid = Polygon([(X0 + 4, Y0 - 4), (X0 + 12, Y0 + 4), (X0 + 12, Y0 - 4), (X0 + 4, Y0 + 4), (X0 + 4, Y0 - 4)])
    obstacles = gpd.GeoDataFrame(geometry=[invalid, box(X0 - 8, Y0 - 1, X0 - 6, Y0 + 5)], crs=CRS)
    obstacles.index = ["wall", "wall"]
    obstacles = obstacles.rename_geometry("footprints")
    result = simulate_noise_grid(sources, obstacles, output="receivers")
    assert not result.empty
    assert result.crs == sources.crs
    assert not obstacles.geometry.is_valid.iloc[0]


@pytest.mark.parametrize("parameter", ["sources", "obstacles", "trees", "territory"])
def test_missing_crs_names_the_parameter(parameter):
    geometry = gpd.GeoSeries([box(X0, Y0, X0 + 10, Y0 + 10)])
    options = {"sources": _source((0, 0)), parameter: geometry}
    with pytest.raises(ValueError, match=rf"{parameter} must have a CRS"):
        simulate_noise_grid(**options)


@pytest.mark.parametrize("empty", ["sources", "geometry", "territory", "quiet"])
def test_empty_noise_results_preserve_schema_and_crs(empty):
    options = {"sources": _source((0, 0))}
    if empty == "sources":
        options["sources"] = options["sources"].iloc[:0]
    elif empty == "geometry":
        options["sources"] = gpd.GeoDataFrame(geometry=[Point()], crs=CRS)
    elif empty == "territory":
        options["territory"] = box(X0 + 1000, Y0 + 1000, X0 + 1020, Y0 + 1020)
    else:
        options["target_noise_db"] = 100
    for result in simulate_noise_grid(output="both", **options):
        assert result.empty and result.crs.to_epsg() == CRS
        assert list(result.columns) == ["noise_level", "geometry"]


def test_text_source_levels_fail_with_the_column_name():
    with pytest.raises(ValueError, match="source_noise_db"):
        simulate_noise_grid(_source((0, 0)).assign(source_noise_db="loud"))


@pytest.mark.parametrize(
    "temperature, frequency, rate",
    [
        (20, 2000, 0.0096),
        (0, 8000, 0.156),
        (15, 500, 0.0024),
        (20, 750, 0.004),
        (15, 750, 0.003475),
        (-50, 100_000, 0.156),
        (40, 63, 0.0),
    ],
)
def test_air_absorption_against_tabulated_and_interpolated_rates(temperature, frequency, rate):
    sources = _source((0, 0), level=90, freq=frequency)
    receivers = simulate_noise_grid(
        sources,
        air_temperature=temperature,
        territory=box(X0 + 18, Y0 - 1, X0 + 22, Y0 + 1),
        output="receivers",
    )
    assert _level_at(receivers, 20, 0) == pytest.approx(90 - 20 * np.log10(20) - 20 * rate, abs=1e-6)


def _street_network():
    lines = [LineString([(X0 + x, Y0 - 900), (X0 + x + 60, Y0 + 900)]) for x in (-700, -250, 300, 800)]
    lines += [LineString([(X0 - 900, Y0 + y), (X0 + 900, Y0 + y + 40)]) for y in (-600, 150, 700)]
    return gpd.GeoDataFrame({"source_noise_db": [88, 80, 80, 92, 80, 88, 80]}, geometry=lines, crs=CRS)


def _joined(exact, other):
    at = {
        name: pd.MultiIndex.from_arrays([t.geometry.x.round(3), t.geometry.y.round(3)])
        for name, t in (("exact", exact), ("other", other))
    }
    levels = pd.DataFrame(
        {
            "exact": pd.Series(exact["noise_level"].to_numpy(), at["exact"]),
            "other": pd.Series(other["noise_level"].to_numpy(), at["other"]),
        }
    )
    return levels


@pytest.mark.parametrize("tolerance", [0.5, 1, 3])
def test_every_metre_of_a_street_is_heard_once_with_a_tolerance(tolerance):
    options = {"target_noise_db": 45, "cell_size": 20, "output": "receivers"}
    levels = _joined(
        simulate_noise_grid(_street_network(), **options),
        simulate_noise_grid(_street_network(), tolerance_db=tolerance, **options),
    )
    # without obstacles nothing but the place of the samples changes
    only_one = levels[levels.isna().any(axis=1)]
    assert only_one.max().max() < 45 + tolerance  # at the lowest level reported
    difference = (levels["exact"] - levels["other"]).abs()
    x, y = (levels.index.get_level_values(k) for k in (0, 1))
    among_streets = (abs(x - X0) < 900) & (abs(y - Y0) < 900)
    assert difference[among_streets].max() < 0.1 * tolerance
    # at the edge of hearing samples are left out one by one
    assert difference.max() < tolerance


@pytest.mark.parametrize("height", [None, 9.0])
def test_levels_between_houses_stay_within_the_tolerance(height):
    houses = [box(X0 + x, Y0 + y, X0 + x + 45, Y0 + y + 14) for x in range(-640, 700, 90) for y in range(-560, 680, 60)]
    streets = _street_network()
    houses = gpd.GeoDataFrame(geometry=houses, crs=CRS)
    houses = houses[houses.distance(streets.union_all()) > 5]
    options = {
        "target_noise_db": 45,
        "cell_size": 25,
        "default_height": height,
        "reflections": 1,
        "territory": box(X0 - 500, Y0 - 500, X0 + 500, Y0 + 500),
        "output": "receivers",
    }
    exact = simulate_noise_grid(streets, houses, **options)
    fast = simulate_noise_grid(streets, houses, tolerance_db=0.5, **options)
    difference = _joined(exact, fast).pipe(lambda t: t["other"] - t["exact"])
    assert exact.attrs == fast.attrs
    assert difference.notna().mean() > 0.99
    assert (difference.abs() <= 0.5).mean() > 0.9
    assert abs(difference.mean()) < 0.1


def test_points_are_never_joined_and_a_negative_tolerance_is_refused():
    points = _source((0, 0), (3, 0), (200, 40))
    assert_geodataframe_equal(
        simulate_noise_grid(points, cell_size=5.0, output="receivers"),
        simulate_noise_grid(points, cell_size=5.0, output="receivers", tolerance_db=3),
    )
    with pytest.raises(ValueError, match="tolerance_db"):
        simulate_noise_grid(points, tolerance_db=-1)
