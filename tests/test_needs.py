import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from iduedu import UrbanGraph, od_matrix
from shapely.geometry import LineString, Point, box

from objectnat import get_everyday_needs, load_example
from objectnat.methods.accessibility._utils import snap_nodes
from objectnat.methods.accessibility.opportunities import _walkable_nodes

CRS = 32636


@pytest.fixture
def street():
    """A straight street with a node every 100 m, 2 minutes apart, and a separate piece of street 2 km away."""
    start = np.array([*range(0, 900, 100), 2000])
    x = np.array([*range(0, 1000, 100), 2000, 2100])
    nodes = gpd.GeoDataFrame(geometry=[Point(p, 0) for p in x], crs=CRS)
    edges = gpd.GeoDataFrame(
        {
            "u": np.searchsorted(x, start),
            "v": np.searchsorted(x, start + 100),
            "length_meter": 100.0,
            "time_min": 2.0,
            "type": "walk",
        },
        geometry=[LineString([(p, 0), (p + 100, 0)]) for p in start],
        crs=CRS,
    )
    return UrbanGraph(nodes, edges, is_multigraph=False, is_directed=False)


def homes(*positions):
    return gpd.GeoDataFrame({"people": [1] * len(positions)}, geometry=[Point(x, 5) for x in positions], crs=CRS)


def places(**kinds):
    rows = [(kind, shape) for kind, shapes in kinds.items() for shape in shapes]
    return gpd.GeoDataFrame({"category": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=CRS)


def test_counts_times_and_missing_needs(street):
    found = places(shop=[Point(0, 3), Point(600, 3)], school=[Point(900, 3)], none=[])
    source = homes(0, 500, 2000)
    result = get_everyday_needs(street, origins=source, places=found, limits=(4, 10))
    assert result["to_shop"].tolist()[:2] == [0, 2]
    assert result["to_school"].tolist()[:2] == [18, 8]
    assert result["needs_within_4"].tolist() == [1, 1, 0] and result["needs_within_10"].tolist() == [1, 2, 0]
    assert result["to_all_needs"].tolist()[:2] == [18, 8]
    assert result["last_need"].tolist()[:2] == ["school", "school"]
    assert result["missing"].tolist() == ["school", "school", "school, shop"]
    assert result.loc[2, ["to_shop", "to_school", "to_all_needs"]].isna().all()  # the separate piece
    assert result.attrs["needs"] == ["school", "shop"]
    assert list(source.columns) == ["people", "geometry"] and result["people"].tolist() == [1, 1, 1]


def test_chosen_needs_and_length(street):
    found = places(shop=[Point(0, 3)], bar=[Point(300, 3)])
    result = get_everyday_needs(
        street,
        origins=homes(200),
        places=found,
        needs=["shop", "clinic"],
        limits=250,
        weight_type="length_meter",
    )
    assert result.loc[0, "to_shop"] == 200 and result.loc[0, "needs_within_250"] == 1
    assert result.loc[0, "missing"] == "clinic" == result.loc[0, "last_need"]
    assert np.isnan(result.loc[0, "to_all_needs"]) and "to_bar" not in result


def test_park_is_entered_at_its_edge(street):
    park = places(park=[box(180, 20, 720, 400)])
    result = get_everyday_needs(street, origins=homes(0, 900), places=park)
    assert result["to_park"].tolist() == [4, 4]
    far = get_everyday_needs(street, origins=homes(0, 900), places=park, entrance_distance=0)
    assert far["to_park"].max() > 4  # one entrance only


def test_opening_hours_need_an_arrival_time(street):
    found = places(shop=[Point(0, 3)]).assign(opens="09:00", closes="21:00")
    with pytest.raises(ValueError, match="arrival_time"):
        get_everyday_needs(street, origins=homes(0), places=found, opens_column="opens", closes_column="closes")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"limits": 0}, "limits"),
        ({"category_column": "kind"}, "no column"),
        ({"places": places(shop=[])}, "no needs"),
    ],
)
def test_bad_arguments(street, change, message):
    options = {"origins": homes(0), "places": places(shop=[Point(0, 3)]), **change}
    with pytest.raises(ValueError, match=message):
        get_everyday_needs(street, **options)


def test_example_district_against_the_matrix():
    graph, buildings, found = load_example("graph"), load_example("buildings"), load_example("places")
    result = get_everyday_needs(graph, origins=buildings, places=found)
    assert len(result.attrs["needs"]) == 9
    points = found[(found["category"] == "health") & (found.geom_type == "Point")]
    points = pd.concat([points, found[(found["category"] == "health") & (found.geom_type != "Point")]])
    result = get_everyday_needs(graph, origins=buildings, places=points, entrance_distance=0)
    sample = buildings.sample(40, random_state=1)
    nodes = _walkable_nodes(graph)
    matrix = od_matrix(
        graph,
        origins_nodes=snap_nodes(nodes, sample.geometry, ""),
        destination_nodes=pd.unique(snap_nodes(nodes, points.geometry, "")),
        distance_format="dense",
    )
    assert result.loc[sample.index, "to_health"].to_numpy() == pytest.approx(matrix.min(axis=1), abs=1e-3)


def test_series_missing_rows_and_empty_origins(street):
    found = places(shop=[Point(0, 3), None])
    result = get_everyday_needs(street, origins=homes(0, 200).geometry, places=found)
    assert result["to_shop"].tolist() == [0, 4]
    empty = get_everyday_needs(street, origins=homes(0).iloc[:0], places=found)
    assert empty.empty and "to_all_needs" in empty
    assert get_everyday_needs(street, origins=homes(0), places=found, limits=[5])["needs_within_5"].tolist() == [1]
