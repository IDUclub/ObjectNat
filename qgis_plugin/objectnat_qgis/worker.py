"""Calculations of the plugin. Runs in a separate process with ObjectNat, never inside QGIS.

``python worker.py job.json``: the job names a tool, its layers (GeoPackage files), values and output files. The
output is read by the plugin: ``PROGRESS n``, ``ERROR text`` and messages for the log.
"""

import hashlib
import json
import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

STOREY = 3.0  # metres
MAX_CELLS = 30_000_000
# how far one can get in a minute, for the area of a downloaded network
SPEED = {"walk": 90.0, "intermodal": 400.0, "drive": 800.0}


# the main Overpass server is overloaded at times, the second one is a public mirror of VK Maps
SERVERS = ("https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter")


class UserError(Exception):
    """A problem with the input, shown without a traceback."""


class Job:
    def __init__(self, data: dict):
        self.values = data["values"]
        self.outputs = data["outputs"]
        self.layers = {}
        crs = None
        for name, path in data["layers"].items():
            if path is None:
                self.layers[name] = None
                continue
            frame = gpd.read_file(path, engine="pyogrio")
            frame = frame[~(frame.geometry.isna() | frame.geometry.is_empty)].reset_index(drop=True)
            if frame.empty:
                raise UserError(f"The layer {name} has no features")
            frame["geometry"] = shapely.force_2d(frame.geometry.values)
            if crs is None:  # all calculations are in metres
                metres = frame.crs.is_projected and frame.crs.axis_info[0].unit_conversion_factor == 1
                web = frame.crs.to_epsg() == 3857  # its metres are not metres away from the equator
                crs = frame.crs if metres and not web else frame.estimate_utm_crs()
            self.layers[name] = frame.to_crs(crs)
        self.crs = crs

    def __getitem__(self, name):
        return self.layers[name] if name in self.layers else self.values.get(name)

    def buildings(self) -> gpd.GeoDataFrame:
        """Footprints with the column ``height_m`` from the height, the storeys or the default."""
        frame = polygons(self["BUILDINGS"])
        height = pd.Series(np.nan, index=frame.index)
        for column, factor in ((self["HEIGHT"], 1.0), (self["STOREYS"], STOREY)):
            if column:
                values = pd.to_numeric(frame[column], errors="coerce") * factor
                height = height.fillna(values.where(values > 0))
        print(f"{int(height.isna().sum())} of {len(frame)} buildings get the default height")
        return frame[["geometry"]].assign(height_m=height.fillna(self["DEFAULT_HEIGHT"]))

    def area(self, layer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """The chosen extent or the extent of a layer."""
        extent = self["AREA"]
        if extent:
            frame = gpd.GeoDataFrame(geometry=[shapely.from_wkt(extent["wkt"])], crs=extent["crs"])
            return frame.to_crs(self.crs or frame.estimate_utm_crs())
        return gpd.GeoDataFrame(geometry=[shapely.box(*layer.total_bounds)], crs=layer.crs)

    def raster(self, points: gpd.GeoDataFrame, column: str) -> None:
        from objectnat import rasterize

        if points.empty:
            raise UserError("There is no open ground with a value in the area")
        rasterize(points, column).to_geotiff(self.outputs["RASTER"])

    def write(self, name: str, frame: gpd.GeoDataFrame) -> None:
        if name not in self.outputs:
            return
        frame = frame[~(frame.geometry.isna() | frame.geometry.is_empty)]
        if frame.empty:
            print("The result has no features")
        for column in frame.columns.drop("geometry"):
            if frame[column].dtype == object:
                frame = frame.assign(**{column: frame[column].map(lambda v: v if v is None else str(v))})
        kinds = set(frame.geom_type.str.removeprefix("Multi"))
        kind = "Multi" + kinds.pop() if len(kinds) == 1 and "Point" not in kinds else None
        if frame.empty:
            kind = "MultiPolygon"
        elif kind:
            frame = frame.set_geometry(multi(frame))
        frame.to_file(self.outputs[name], driver="GPKG", engine="pyogrio", geometry_type=kind)


def multi(frame):
    make = {"Polygon": shapely.MultiPolygon, "LineString": shapely.MultiLineString}
    return [make[g.geom_type]([g]) if g.geom_type in make else g for g in frame.geometry]


def polygons(frame):
    """Valid polygons: footprints drawn by hand cross themselves now and then."""
    broken = ~frame.is_valid
    if broken.any():
        print(f"{int(broken.sum())} invalid polygons repaired")
        frame = frame.assign(geometry=frame.geometry.where(~broken, frame.buffer(0)))
        frame = frame[~frame.is_empty].reset_index(drop=True)
    return frame


def check_cells(area, cell):
    cells = float(area.area.sum()) / cell**2
    if cells > MAX_CELLS:
        raise UserError(f"{cells / 1e6:.0f} million cells: choose a smaller area or a larger cell size")
    print(f"{cells / 1e6:.2f} million cells")


def load_graph(job, places):
    """The network from the chosen file, from an earlier download or from OpenStreetMap."""
    from iduedu import read_urban_graph

    if job["GRAPH"]:
        return read_urban_graph(job["GRAPH"])
    kind, cutoff = job["NETWORK"], job["CUTOFF"]
    reach = cutoff if job["UNIT"] == "length_meter" else cutoff * SPEED[kind]
    reach = min(max(reach, 500.0), 20_000.0)
    hull = shapely.convex_hull(shapely.union_all(places.geometry.values)).buffer(reach, quad_segs=4)
    territory = gpd.GeoSeries([hull], crs=places.crs).to_crs(4326).iloc[0]
    return build_graph(kind, territory, job["PBF"], job["SOURCE"])


def answers(server) -> bool:
    """Whether an Overpass server answers a tiny query within 20 seconds; an overloaded one keeps the client waiting."""
    import iduedu
    import requests

    try:
        query = {"data": "[out:json][timeout:5];node(1);out ids;"}
        response = requests.post(server, data=query, timeout=20, headers={"User-Agent": iduedu.config.user_agent})
        return response.ok and "elements" in response.json()
    except (requests.RequestException, ValueError):
        return False


def build_graph(kind, territory, pbf=None, source="overpass"):
    """The network of a territory from an .osm.pbf file, a Geofabrik extract or an Overpass server, kept for later."""
    import iduedu

    folder = Path(os.environ.get("OBJECTNAT_QGIS_DATA") or Path.home() / ".cache" / "objectnat-qgis")
    origin = source
    if pbf:
        pbf = Path(pbf)
        if not pbf.is_file():
            raise UserError(f"The file {pbf} does not exist")
        origin = f"{pbf.resolve()} {pbf.stat().st_size} {pbf.stat().st_mtime_ns}"  # an updated file is read again
    key = hashlib.sha256(f"{kind} {origin} {shapely.set_precision(territory, 1e-4).wkt}".encode()).hexdigest()[:16]
    path = folder / "graphs" / f"{kind}-{key}.urbangraph"
    if path.exists():
        print(f"Network built on {time.strftime('%Y-%m-%d', time.localtime(path.stat().st_mtime))}: {path}")
        return iduedu.read_urban_graph(path)
    build = {"walk": iduedu.get_walk_graph, "drive": iduedu.get_drive_graph, "intermodal": iduedu.get_intermodal_graph}
    if pbf:
        graph = graph_from_file(build[kind], territory, pbf)
    elif source == "geofabrik":
        graph = graph_from_file(build[kind], territory, geofabrik_file(territory, folder / "geofabrik"))
    else:
        graph = graph_from_overpass(build[kind], territory)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph.write(path)
    return graph


def graph_from_file(build, territory, pbf):
    import iduedu

    print(f"Reading the network from {pbf} ({pbf.stat().st_size / 1e6:.0f} MB)...")
    try:
        with iduedu.use_pbf(pbf):
            graph = build(territory=territory)
    except Exception as error:
        raise UserError(
            f"No network could be built from {pbf.name}. Does the file cover the area? ({error})"
        ) from error
    if graph.edges_gdf.empty:
        raise UserError(f"{pbf.name} has no streets in the area")
    return graph


def geofabrik_file(territory, folder):
    """The area cut out of the smallest Geofabrik extract that covers it; the extract is downloaded once."""
    import iduedu

    try:
        region = iduedu.find_geofabrik_region(territory, out_dir=folder)
        extract = folder / f"{region}-latest.osm.pbf"
        with progress_of(extract, region):
            return iduedu.download_osm_pbf(territory=territory, region=region, out_dir=folder)
    except Exception as error:
        raise UserError(f"The Geofabrik extract could not be used: {error}") from error


@contextmanager
def progress_of(extract, region):
    """Report the size of a file while it is downloaded: an extract may take hundreds of megabytes."""
    if extract.exists():
        print(f"Geofabrik extract {region}, downloaded earlier: {extract}")
        yield
        return
    print(f"Downloading the Geofabrik extract {region}. It is large, but it is kept for all later runs.")
    print("If you cancel, the next run continues from the same place.")
    part, finished = extract.with_name(extract.name + ".part"), threading.Event()

    def watch():
        shown = 0
        while not finished.wait(2):
            size = part.stat().st_size / 1e6 if part.exists() else 0
            if size - shown >= 25:
                shown = size
                print(f"{size:.0f} MB", flush=True)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()


def graph_from_overpass(build, territory):
    import iduedu

    print("Downloading the network from OpenStreetMap...")
    iduedu.config.set_rate_limit(max_retries=1)
    iduedu.config.set_timeout(90)
    problem = "no server answers"
    for server in SERVERS:
        if not answers(server):
            print(f"No answer from {server}")
            continue
        iduedu.config.set_overpass_url(server)
        try:
            return build(territory=territory)
        except Exception as error:  # pylint: disable=broad-exception-caught
            problem = error
            print(f"{server}: {error}")
    raise UserError(
        "The Overpass servers of OpenStreetMap did not provide the network. Try later, or choose the Geofabrik extract "
        f"or your own .osm.pbf file as the source ({problem})"
    )


def isochrones(job):
    from objectnat import get_graph_isochrones, get_stepped_graph_isochrones

    origins = job["ORIGINS"]
    graph = load_graph(job, origins)
    print("PROGRESS 60")
    options = dict(
        gdf_origins=origins, weight_type=job["UNIT"], weight_value_cutoff=job["CUTOFF"], geometry_type=job["SHAPE"]
    )
    if job["STEP"]:
        result = get_stepped_graph_isochrones(graph, step=job["STEP"], **options)
        result = result.sort_values("dist", ascending=False)
    else:
        result = get_graph_isochrones(graph, **options)
    job.write("OUTPUT", result)


def coverage(job):
    from objectnat import get_graph_coverage

    services = job["SERVICES"]
    services = services.set_geometry(services.representative_point())
    graph = load_graph(job, services)
    print("PROGRESS 60")
    zones = get_graph_coverage(
        graph, gdf_destinations=services, weight_type=job["UNIT"], weight_value_cutoff=job["CUTOFF"]
    )
    attributes = services.drop(columns=["geometry", *zones.columns.intersection(services.columns).drop("geometry")])
    job.write("OUTPUT", zones.join(attributes))


def provision(job):
    from iduedu import od_matrix

    from objectnat import get_provision_buildings, get_provision_links, get_provision_services, get_service_provision

    buildings, services = job["BUILDINGS"], job["SERVICES"]
    demand = pd.to_numeric(buildings[job["DEMAND"]], errors="coerce").fillna(0).round().astype(int)
    capacity = pd.to_numeric(services[job["CAPACITY"]], errors="coerce").fillna(0).round().astype(int)
    used = demand > 0
    if not used.any() or not (capacity > 0).any():
        raise UserError("The demand of all buildings or the capacity of all services is zero")
    print(f"{int(used.sum())} buildings with a demand of {demand.sum()}, services with a capacity of {capacity.sum()}")
    buildings = buildings[used].assign(demand=demand)
    services = services.assign(capacity=capacity)
    places = pd.concat([buildings[["geometry"]], services[["geometry"]]])
    graph = load_graph(job, places)
    print("PROGRESS 50")
    limit = job["CUTOFF"]
    matrix = od_matrix(
        graph,
        gdf_origins=buildings.set_geometry(buildings.representative_point()),
        gdf_destinations=services.set_geometry(services.representative_point()),
        weight="time_min",
        threshold=3 * limit,  # demand is not sent farther than that
    )
    print("PROGRESS 80")
    result = get_service_provision(
        buildings=buildings, services=services, distance_matrix=matrix, threshold=limit, seed=0
    )
    job.write("OUTPUT", get_provision_buildings(buildings.drop(columns="demand"), result))
    job.write("OUTPUT_SERVICES", get_provision_services(services.drop(columns="capacity"), result))
    if "OUTPUT_LINKS" in job.outputs:
        job.write("OUTPUT_LINKS", get_provision_links(buildings, services, result).reset_index(drop=True))


def network(job):
    territory = job.area(None).to_crs(4326).geometry.iloc[0]
    graph = build_graph(job["NETWORK"], territory, job["PBF"], job["SOURCE"])
    target = Path(job.outputs["GRAPH_FILE"])
    graph.write(target if target.suffix == ".urbangraph" else target.with_suffix(".urbangraph"))
    columns = [c for c in ("type", "length_meter", "time_min", "geometry") if c in graph.edges_gdf]
    job.write("OUTPUT", graph.edges_gdf[columns].reset_index(drop=True))


def insolation(job):
    from objectnat import get_insolation

    buildings = job.buildings()
    area = job.area(buildings)
    check_cells(area, job["CELL"])
    trees = job["TREES"]
    points = get_insolation(
        buildings,
        job["DATE"],
        area=area,
        height_column="height_m",
        grid_step=job["CELL"],
        trees=trees[["geometry"]] if trees is not None else None,
    )
    job.raster(points, "sun_hours")


def facades(job):
    from objectnat import get_facade_insolation

    buildings = job.buildings()
    points = get_facade_insolation(
        buildings,
        job["DATE"],
        area=job.area(buildings) if job["AREA"] else None,
        height_column="height_m",
        spacing=job["SPACING"],
        norm_hours=job["NORM"],
    )
    job.write("OUTPUT", points)


def noise(job):
    from objectnat import simulate_noise_grid

    sources = job["SOURCES"]
    level = pd.Series(np.nan, index=sources.index)
    if job["LEVEL"]:
        level = pd.to_numeric(sources[job["LEVEL"]], errors="coerce")
    sources = sources[["geometry"]].assign(source_noise_db=level.fillna(job["DEFAULT_LEVEL"]).astype(float))
    trees = job["TREES"]
    zones, receivers = simulate_noise_grid(
        sources,
        polygons(job["BUILDINGS"])[["geometry"]],
        geometric_mean_freq_hz=job["FREQUENCY"],
        trees=trees[["geometry"]] if trees is not None else None,
        target_noise_db=job["LOWEST"],
        db_sim_step=5,
        grid_step=job["CELL"],
        output="both",
    )
    job.raster(receivers, "noise_level")
    job.write("OUTPUT", zones)


def visibility(job):
    from objectnat import get_visibility

    obstacles = polygons(job["BUILDINGS"])[["geometry"]]
    job.write("OUTPUT", get_visibility(job["OBSERVERS"], obstacles, job["DISTANCE"], isovist_metrics=True))


def viewshed(job):
    from objectnat import get_viewshed

    result = get_viewshed(
        job["OBSERVERS"],
        job.buildings(),
        job["DISTANCE"],
        height_column="height_m",
        observer_height=job["EYE"],
        target_height=job["TARGET"],
        cell_size=job["CELL"],
    )
    job.write("OUTPUT", result)


def exposure(job):
    from objectnat import get_viewshed_catchment

    points = get_viewshed_catchment(
        job["OBSERVERS"][["geometry"]],
        job.buildings(),
        view_distance=job["DISTANCE"],
        height_column="height_m",
        target_height=job["TARGET"],
        cell_size=job["CELL"],
    )
    job.raster(points, "count")


def openness(job):
    from objectnat import get_isovist_grid

    obstacles = polygons(job["BUILDINGS"])[["geometry"]]
    area = job.area(obstacles)
    check_cells(area, job["CELL"])
    points = get_isovist_grid(obstacles, area, view_distance=job["DISTANCE"], cell_size=job["CELL"])
    job.raster(points, "visible_share")


def centrelines(job):
    from objectnat import get_straight_skeleton

    job.write("OUTPUT", get_straight_skeleton(polygons(job["POLYGONS"]), include_bisectors=job["BRANCHES"]))


TOOLS = {
    f.__name__: f
    for f in (
        isochrones, coverage, provision, network, insolation, facades, noise, visibility, viewshed, exposure,
        openness, centrelines,
    )
}  # fmt: skip


def main(path: str) -> int:
    try:
        import objectnat

        objectnat.config.set_enable_tqdm(False)
        print(f"ObjectNat {objectnat.__version__}")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        job = Job(data)
        print("PROGRESS 10")
        start = time.perf_counter()
        TOOLS[data["tool"]](job)
        print(f"Calculated in {time.perf_counter() - start:.1f} s")
        print("PROGRESS 100")
        return 0
    except UserError as error:
        print(f"ERROR {error}")
    except Exception as error:  # pylint: disable=broad-exception-caught
        traceback.print_exc(file=sys.stdout)
        print(f"ERROR {type(error).__name__}: {' '.join(str(error).split())}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
