"""Road class and traffic inputs for the noise grid."""

import geopandas as gpd
import numpy as np
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import LineString, box

from objectnat import config
from objectnat.methods.noise import get_road_noise, simulate_noise_grid


def test_road_classes_traffic_and_tunnels_feed_the_grid(monkeypatch):
    messages = []
    monkeypatch.setattr(config.logger, "warning", messages.append)
    roads = gpd.GeoDataFrame(
        {
            "kind": ["trunk_link", "tram", "track", "primary", "footway", "service"],
            "tunnel": ["no", None, "", "culvert", "", "yes"],
            "count": [40_000, None, None, None, None, None],
        },
        geometry=[LineString([(399_950, 6_600_000 + y), (400_050, 6_600_000 + y)]) for y in range(6)],
        crs=32636,
        index=["ramp", "other", "other", "hidden", "unknown", "hidden"],
    ).rename_geometry("line")
    before = roads.copy()
    result = get_road_noise(roads, class_column="kind", levels={"trunk": 72, "track": 50}, vehicles_column="count")
    assert result.index.tolist() == ["ramp", "other", "other"]
    assert result.source_noise_db.tolist() == pytest.approx([72 + 10 * np.log10(2), 70, 50])
    assert (result.geometric_mean_freq_hz == 1000).all()
    assert messages == ["roads: 1 rows without a known noise level are left out"]
    assert_geodataframe_equal(roads, before)

    receivers = simulate_noise_grid(result, territory=box(399_980, 6_600_005, 400_020, 6_600_020), output="receivers")
    assert not receivers.empty
    assert receivers.crs == roads.crs


def test_unknown_road_classes_give_an_empty_source_layer():
    roads = gpd.GeoDataFrame({"highway": ["footway"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=32636)
    result = get_road_noise(roads)
    assert result.empty and result.crs == roads.crs
    assert {"geometry", "source_noise_db", "geometric_mean_freq_hz"} <= set(result.columns)


def test_road_input_errors_name_the_parameter():
    roads = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])])
    with pytest.raises(ValueError, match="roads must have a CRS"):
        get_road_noise(roads)
    with pytest.raises(ValueError, match="class_column.*highway"):
        get_road_noise(roads.set_crs(32636))
