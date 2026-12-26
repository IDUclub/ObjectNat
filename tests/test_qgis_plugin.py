"""Calculations of the QGIS plugin (its worker process) and the plugin files that can be checked without QGIS."""

import ast
import importlib
import importlib.util
import json
import sys
import types
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
import shapely

PLUGIN = Path(__file__).resolve().parents[1] / "qgis_plugin" / "objectnat_qgis"
AREA = shapely.box(346800, 6648400, 347300, 6648900)


def load(name):
    spec = importlib.util.spec_from_file_location(f"objectnat_qgis_{name}", PLUGIN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def worker():
    return load("worker")


@pytest.fixture
def run(worker, tmp_path, buildings_data, capsys):
    """Run a tool the way the plugin does: layers as GeoPackage files, the job as JSON."""
    buildings = buildings_data[buildings_data.intersects(AREA)][["storeys_count", "demand", "geometry"]]
    points = [shapely.Point(x, y) for x in (346850, 347050, 347250) for y in (6648450, 6648650, 6648850)]
    observers = gpd.GeoDataFrame({"n": range(9)}, geometry=points, crs=buildings.crs)
    observers = observers[~observers.within(buildings.union_all())]
    road = gpd.GeoDataFrame({"db": [80.0]}, geometry=[shapely.LineString(points[::8])], crs=buildings.crs)
    layers = {"BUILDINGS": buildings, "OBSERVERS": observers, "SOURCES": road, "POLYGONS": buildings.iloc[:20]}

    def call(tool, names, outputs, crs=None, **values):
        job = {"tool": tool, "layers": {}, "values": values, "outputs": {}}
        for name in names:
            frame = layers[name] if crs is None else layers[name].to_crs(crs)
            frame.to_file(tmp_path / f"{name}.gpkg")
            job["layers"][name] = str(tmp_path / f"{name}.gpkg")
        for name in outputs:
            suffix = "tif" if name == "RASTER" else "gpkg"
            job["outputs"][name] = str(tmp_path / f"out_{name}.{suffix}")
        (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
        code = worker.main(str(tmp_path / "job.json"))
        return code, job["outputs"], capsys.readouterr().out

    return call


HEIGHTS = {"HEIGHT": None, "STOREYS": "storeys_count", "DEFAULT_HEIGHT": 6}


@pytest.mark.parametrize(
    "tool, layers, values",
    [
        ("visibility", ["OBSERVERS", "BUILDINGS"], {"DISTANCE": 200}),
        ("viewshed", ["OBSERVERS", "BUILDINGS"], {"DISTANCE": 200, "EYE": 1.6, "TARGET": 0, "CELL": 5, **HEIGHTS}),
        ("facades", ["BUILDINGS"], {"DATE": "2026-04-22", "SPACING": 10, "NORM": 2, "AREA": None, **HEIGHTS}),
        ("centrelines", ["POLYGONS"], {"BRANCHES": False}),
    ],
)
def test_vector_tools(run, tool, layers, values):
    code, outputs, log = run(tool, layers, ["OUTPUT"], **values)
    assert code == 0, log
    result = gpd.read_file(outputs["OUTPUT"])
    assert len(result) and result.crs.to_epsg() == 32636


@pytest.mark.parametrize(
    "tool, layers, values",
    [
        ("insolation", ["BUILDINGS"], {"DATE": "2026-06-21", "CELL": 10, "AREA": None, **HEIGHTS}),
        ("openness", ["BUILDINGS"], {"DISTANCE": 100, "CELL": 10, "AREA": None}),
        ("exposure", ["OBSERVERS", "BUILDINGS"], {"DISTANCE": 200, "TARGET": 0, "CELL": 10, **HEIGHTS}),
        (
            "noise",
            ["SOURCES", "BUILDINGS"],
            {"LEVEL": "db", "DEFAULT_LEVEL": 70, "FREQUENCY": 1000, "LOWEST": 45, "CELL": 10},
        ),
    ],
)
def test_raster_tools(run, tool, layers, values):
    rasterio = pytest.importorskip("rasterio")
    code, outputs, log = run(tool, layers, ["RASTER"], **values)
    assert code == 0, log
    with rasterio.open(outputs["RASTER"]) as file:
        assert file.crs.to_epsg() == 32636
        assert file.read(1, masked=True).max() > 0


def test_layers_in_degrees_are_projected(run):
    code, outputs, log = run("visibility", ["OBSERVERS", "BUILDINGS"], ["OUTPUT"], crs=4326, DISTANCE=200)
    assert code == 0, log
    assert gpd.read_file(outputs["OUTPUT"]).crs.to_epsg() == 32636


def test_too_many_cells_is_explained(run):
    code, _, log = run("openness", ["BUILDINGS"], ["RASTER"], DISTANCE=100, CELL=0.05, AREA=None)
    assert code == 1
    assert "ERROR" in log and "larger cell size" in log and "Traceback" not in log


def test_height_comes_from_the_first_field_with_a_value(worker):
    job = worker.Job({"values": {**HEIGHTS, "HEIGHT": "h"}, "outputs": {}, "layers": {}})
    job.layers["BUILDINGS"] = gpd.GeoDataFrame(
        {"h": ["12.5", None, None], "storeys_count": [1, 4, 0]}, geometry=[shapely.box(0, 0, 9, 9)] * 3, crs=32636
    )
    assert job.buildings()["height"].tolist() == [12.5, 12.0, 6.0]


def test_network_comes_from_the_chosen_source_and_is_kept(worker, monkeypatch, tmp_path):
    class Graph:
        def write(self, path):
            path.write_bytes(b"graph")

    calls = []
    monkeypatch.setenv("OBJECTNAT_QGIS_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(worker, "graph_from_file", lambda build, area, pbf: calls.append(pbf.name) or Graph())
    monkeypatch.setattr(worker, "graph_from_overpass", lambda build, area: calls.append("overpass") or Graph())
    monkeypatch.setattr(worker, "geofabrik_file", lambda area, folder: folder / "extract.osm.pbf")
    monkeypatch.setattr("iduedu.read_urban_graph", lambda path: calls.append("kept"))
    area, own = shapely.box(30.24, 59.94, 30.26, 59.95), tmp_path / "own.osm.pbf"
    own.write_bytes(b"1")
    worker.build_graph("walk", area)
    worker.build_graph("walk", area)
    worker.build_graph("walk", area, source="geofabrik")
    worker.build_graph("walk", area, pbf=str(own), source="geofabrik")
    own.write_bytes(b"22")  # an updated file is read again
    worker.build_graph("walk", area, pbf=str(own))
    assert calls == ["overpass", "kept", "extract.osm.pbf", "own.osm.pbf", "own.osm.pbf"]
    with pytest.raises(worker.UserError, match="does not exist"):
        worker.build_graph("walk", area, pbf=str(tmp_path / "missing.osm.pbf"))


def test_every_text_has_a_russian_translation(monkeypatch):
    core = types.ModuleType("qgis.core")
    core.QgsApplication = None
    monkeypatch.setitem(sys.modules, "qgis", types.ModuleType("qgis"))
    monkeypatch.setitem(sys.modules, "qgis.core", core)
    translate = load("i18n").translate
    tree = ast.parse((PLUGIN / "tools.py").read_text(encoding="utf-8"))
    texts = {n.value.strip() for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    texts = {t for t in texts if t[:1].isupper() and not t.isupper() and "*." not in t and "tools" not in t.split()[:1]}
    documented = [n for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef))]
    texts -= {ast.get_docstring(n) for n in documented}
    assert len(texts) > 60
    assert [t for t in texts if translate(t) is None] == []


@pytest.mark.parametrize(
    "interface, system, expected", [("en", "ru", "Noise"), ("ru_RU", "en", "Шум"), ("", "de", "Noise")]
)
def test_texts_follow_the_language_of_the_interface(monkeypatch, interface, system, expected):
    application = types.SimpleNamespace(translation=lambda: interface)
    core = types.ModuleType("qgis.core")
    core.QgsApplication = types.SimpleNamespace(instance=lambda: application, locale=lambda: system)
    monkeypatch.setitem(sys.modules, "qgis", types.ModuleType("qgis"))
    monkeypatch.setitem(sys.modules, "qgis.core", core)
    assert load("i18n").tr("Noise") == expected


def test_packages_of_an_older_plugin_must_be_updated(monkeypatch, tmp_path):
    core = types.ModuleType("qgis.core")
    core.QgsProcessingException = RuntimeError
    core.QgsApplication = types.SimpleNamespace(
        qgisSettingsDirPath=lambda: str(tmp_path), instance=lambda: None, locale=lambda: "ru"
    )
    package = types.ModuleType("plugin_files")
    package.__path__ = [str(PLUGIN)]
    for name, module in {"qgis": types.ModuleType("qgis"), "qgis.core": core, "plugin_files": package}.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("environment", "i18n"):
        monkeypatch.delitem(sys.modules, f"plugin_files.{name}", raising=False)
    environment = importlib.import_module("plugin_files.environment")
    monkeypatch.setattr(environment, "run", lambda *_: pytest.fail("the worker must not start"))
    assert "Сначала запустите" in environment.problem()
    info = environment.packages() / "objectnat-3.7.0.dist-info"
    info.mkdir(parents=True)
    assert environment.problem().startswith("Установлен ObjectNat 3.7.0, этому модулю нужен ObjectNat 4.")
    with pytest.raises(RuntimeError, match="3.7.0"):
        environment.calculate(tmp_path / "job.json", None)
    info.rename(info.with_name("objectnat-4.0.0.dist-info"))
    assert environment.problem() == ""


def test_archive_has_the_files_qgis_needs():
    package = types.ModuleType("package")
    package.__file__ = str(PLUGIN.parent / "package.py")
    exec((PLUGIN.parent / "package.py").read_text(encoding="utf-8"), package.__dict__)  # pylint: disable=exec-used
    with zipfile.ZipFile(package.main()) as archive:
        names = archive.namelist()
    for name in ("__init__.py", "metadata.txt", "LICENSE", "icon.svg", "worker.py"):
        assert f"objectnat_qgis/{name}" in names
    assert not [name for name in names if "__pycache__" in name]
