"""Example data: files of the checkout, and download and cache as in an installed package."""

import hashlib
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from iduedu import UrbanGraph

from objectnat import load_example
from objectnat.methods.utils import examples

DATA = Path(__file__).resolve().parents[1] / examples.FOLDER


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """The package without the repository around it, downloading from the files of this checkout."""
    monkeypatch.setenv("OBJECTNAT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(examples, "FOLDER", "no/such/folder")
    monkeypatch.setattr(examples, "URL", DATA.as_uri() + "/{file}?ref={ref}")
    requested = []

    def urlopen(url, timeout):
        requested.append(url)
        assert timeout > 0
        return open(DATA / url.split("/")[-1].split("?")[0], "rb")  # pylint: disable=consider-using-with

    monkeypatch.setattr(examples.urllib.request, "urlopen", urlopen)
    return requested


@pytest.mark.parametrize("name", list(examples.FILES))
def test_file_matches_its_checksum(name):
    file, digest = examples.FILES[name]
    assert hashlib.sha256((DATA / file).read_bytes()).hexdigest() == digest


def test_examples_fit_together():
    buildings, services = load_example("buildings"), load_example("services")
    travel_times, graph = load_example("travel_times"), load_example("graph")
    assert isinstance(buildings, gpd.GeoDataFrame) and isinstance(travel_times, pd.DataFrame)
    assert isinstance(graph, UrbanGraph) and graph.routes is not None
    assert travel_times.shape == (len(buildings), len(services))
    assert buildings.crs == services.crs == load_example("trees").crs == graph.nodes_gdf.crs
    assert load_example("boundary").to_crs(buildings.crs).intersects(buildings.union_all()).all()


def test_unknown_name_lists_the_available_ones():
    with pytest.raises(ValueError, match="buildings"):
        load_example("houses")


def test_file_is_downloaded_once(installed):
    first, second = load_example("services"), load_example("services")
    assert len(installed) == 1
    assert first.equals(second)


def test_damaged_download_is_refused(installed, monkeypatch, tmp_path):
    monkeypatch.setitem(examples.FILES, "services", ("services.parquet", "0" * 64))
    with pytest.raises(ConnectionError, match="differs"):
        load_example("services")
    assert len(installed) == 2  # the release and master
    assert not list((tmp_path / "cache").glob("*services*"))


def test_no_connection(installed, monkeypatch):
    def offline(url, timeout):
        raise examples.urllib.error.URLError("no network")

    monkeypatch.setattr(examples.urllib.request, "urlopen", offline)
    with pytest.raises(ConnectionError, match="no network"):
        load_example("trees")
    assert not installed
