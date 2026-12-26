"""Example data of the documentation: a district of Saint Petersburg, downloaded on first use."""

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from iduedu import UrbanGraph, read_urban_graph
from pyproj import CRS

from objectnat._config import config
from objectnat._version import VERSION
from objectnat.methods.utils.raster import Raster

ExampleName = Literal[
    "boundary",
    "buildings",
    "services",
    "trees",
    "graph",
    "travel_times",
    "buildings_3d",
    "osm_features",
    "land_cover",
    "places",
]

FOLDER = "docs/methods/examples/examples_data"
URL = "https://raw.githubusercontent.com/IDUclub/ObjectNat/{ref}/" + FOLDER + "/{file}"
TIMEOUT = 60  # seconds

# name -> file and its SHA-256
FILES = {
    "boundary": ("boundary.parquet", "a966001b38f34e3adf0307571661ab5434934a6c7bc056a74c2cc61ad97ff782"),
    "buildings": ("buildings.parquet", "b441879663d8f714ad22e71d343af55bf1dc2826c17b1cc1c10a6b16209dede4"),
    "services": ("services.parquet", "3d600f9389ab61a36ec55ba6773f758214e578e6f1898e7d8fb3e6e2ef203f04"),
    "trees": ("trees.parquet", "cfbc8e41a26363d9df62a6df78eaf5a9fc873412f137b268dc5d1f6d46b089fd"),
    "graph": ("intermodal_graph.urbangraph", "8ecb68380368b1f72c17ea0e641f806563c272f50fa38bd5f57cd41fdb117797"),
    "travel_times": ("matrix_time.parquet", "b5af4046c88ef6e23d1b654027aaf4bf0cb5634c5b4af022668dd312d812636c"),
    "buildings_3d": ("buildings_osm3d.parquet", "6162d3d124c3833d91c34e2b741bd541f65ae7e162be28ebe4ce86019942c46f"),
    "osm_features": ("osm_features.parquet", "ce21397b413c6405eb3556b1b3188f4bca94b11107dcca3bb8a80086cd9a1770"),
    "land_cover": ("land_cover.npz", "95fdd7e100f1b039051adce41503e29b0a7cdccd39c4b24b60379b9a0f34c64e"),
    "places": ("places.parquet", "4eb1a04965b580cfe23b907862ab360040fafae9d9cbb6052af2b85c9fe2a2fc"),
}


def load_example(name: ExampleName) -> gpd.GeoDataFrame | pd.DataFrame | UrbanGraph | Raster:
    """
    Load example data: Vasilyevsky Island, Saint Petersburg, as used in the documentation.

    The file is downloaded from the ObjectNat repository on the first call (all files together take about 7 MB) and
    kept in the user's cache folder, so later calls work offline. The folder is ``~/.cache/objectnat`` or the one in
    the environment variable ``OBJECTNAT_CACHE_DIR``. Reading the files requires ``pyarrow``, which
    ``pip install "objectnat[examples]"`` installs together with the plotting packages of the example notebooks.

    Args:
        name (str):
            Which data to load:

            - ``"boundary"``: border of the district (EPSG:4326);
            - ``"buildings"``: 4101 buildings with ``storeys_count`` (0 means unknown), ``demand`` (school places
              needed) and ``is_living``;
            - ``"services"``: 36 schools with ``capacity``;
            - ``"trees"``: vegetation polygons;
            - ``"graph"``: intermodal ``iduedu.UrbanGraph``, walking and public transport, built from OpenStreetMap;
            - ``"travel_times"``: travel times on foot and by public transport in minutes, rows
              ``buildings.index`` and columns ``services.index``;
            - ``"buildings_3d"``: buildings and building parts with OpenStreetMap height and roof tags;
            - ``"osm_features"``: greenery, water, buildings, streets, railways and trees of OpenStreetMap with their
              tags, 800 m around the district;
            - ``"land_cover"``: classes of ESA WorldCover 2021 in 10 m cells of the same area;
            - ``"places"``: 3208 places of nine everyday needs (``category``: groceries, education, health, transport and
              others) from OpenStreetMap.

    Returns:
        (gpd.GeoDataFrame | pd.DataFrame | iduedu.UrbanGraph | Raster):
            A GeoDataFrame, in EPSG:32636 (metres) except the border; a DataFrame for ``"travel_times"``; an
            ``iduedu.UrbanGraph`` for ``"graph"``; a :class:`~objectnat.Raster` for ``"land_cover"``. The border,
            buildings, vegetation, the graph and the features contain OpenStreetMap data, © OpenStreetMap contributors,
            ODbL. Land cover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data, CC BY 4.0.

    Raises:
        ValueError: If ``name`` is unknown.
        ConnectionError: If the file cannot be downloaded.

    Examples:
        >>> from objectnat import get_insolation, load_example
        >>> buildings = load_example("buildings")
        >>> sun = get_insolation(buildings, "2026-06-21", height_column=None, storeys_column="storeys_count")
    """
    if name not in FILES:
        raise ValueError(f"Unknown example {name!r}; available: {', '.join(FILES)}")
    path = _example_file(*FILES[name])
    if name == "graph":
        return read_urban_graph(path)
    if name == "land_cover":
        with np.load(path) as data:
            return Raster(data["values"], tuple(map(float, data["transform"])), CRS.from_epsg(int(data["epsg"])))
    if name == "travel_times":
        return pd.read_parquet(path)
    return gpd.read_parquet(path)


def _example_file(file: str, digest: str) -> Path:
    """The file from a source checkout, from the cache or, once, from the repository."""
    local = Path(__file__).resolve().parents[3] / FOLDER / file
    if local.exists():
        return local
    folder = Path(os.getenv("OBJECTNAT_CACHE_DIR") or Path.home() / ".cache" / "objectnat")
    cached = folder / f"{digest[:12]}-{file}"
    if not cached.exists():
        folder.mkdir(parents=True, exist_ok=True)
        content = _download(file, digest)
        # written under another name first, so an interrupted call leaves no half of a file
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as part:
            part.write(content)
        os.replace(part.name, cached)
    return cached


def _download(file: str, digest: str) -> bytes:
    errors = []
    for ref in (f"v{VERSION}", "master"):
        url = URL.format(ref=ref, file=file)
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
                content = response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            errors.append(f"{url}: {error}")
            continue
        if hashlib.sha256(content).hexdigest() == digest:
            config.logger.info(f"Downloaded {url}")
            return content
        errors.append(f"{url}: the file differs from the one of ObjectNat {VERSION}")
    raise ConnectionError("Example data cannot be downloaded. " + "; ".join(errors))
