"""Maps of the main page: one neighbourhood of Saint Petersburg computed by six methods on the example data.

    python docs/home_maps.py              # all maps into docs/home/, about a minute
    python docs/home_maps.py sun walk     # only these

The colour scales and their limits are repeated under the maps: see ``docs/index.rst`` and ``docs/_static/home.css``.
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.ndimage import distance_transform_edt

import objectnat as on
from objectnat import load_example

FOLDER = Path(__file__).resolve().parent / "home"
WIDTH, HEIGHT = 1600, 1000  # metres
LEFT, BOTTOM = 347330, 6647560
GROUND, ROOF, PALE, WATER, INK = "#f7f6f3", "#dcdad5", "#ffffff", "#cfdfe8", "#1c1c1c"

on.config.set_enable_tqdm(False)
osm = load_example("osm_features")  # EPSG:32636, metres
polygons = osm.geom_type.isin(["Polygon", "MultiPolygon"])
lines = osm.geom_type.isin(["LineString", "MultiLineString"])
water = osm[polygons & (osm["natural"].eq("water") | osm["water"].notna())]
streets = osm[lines & osm["highway"].notna()]
block = shapely.box(LEFT, BOTTOM, LEFT + WIDTH, BOTTOM + HEIGHT)
territory = gpd.GeoDataFrame(geometry=[block], crs=osm.crs)
buildings = on.get_building_heights(load_example("buildings"), storeys_column="storeys_count", default_height=6)
around = buildings[buildings.intersects(block.buffer(300))]
roofs = shapely.union_all(around.geometry.values)
shapely.prepare(roofs)


def base_map(roof=ROOF):
    figure = plt.figure(figsize=(14, 8.75), dpi=100, facecolor=GROUND)
    ax = figure.add_axes([0, 0, 1, 1])
    water.plot(ax=ax, color=WATER, zorder=1.2)
    around.plot(ax=ax, color=roof, linewidth=0, zorder=2)
    return ax


def draw_point(ax, points, color=INK):
    points.plot(ax=ax, color=color, edgecolor="white", linewidth=2, markersize=150, zorder=6)


def draw_raster(ax, raster, cmap, limits, quiet=np.nan):
    """`quiet` stands for open cells without a value, cells under roofs take the nearest one."""
    values, (cell, _, left, _, _, upper) = np.array(raster.values, dtype=float), raster.transform
    rows, columns = np.indices(values.shape)
    is_open = ~shapely.intersects_xy(roofs, left + cell * (columns + 0.5), upper - cell * (rows + 0.5))
    values = np.where(np.isnan(values) & is_open, quiet, values)
    nearest = distance_transform_edt(np.isnan(values), return_distances=False, return_indices=True)
    raster = raster._replace(values=values[tuple(nearest)])
    raster.plot(ax=ax, cmap=cmap, norm=Normalize(*limits), interpolation="bicubic", zorder=1)


def walk():
    stop = gpd.GeoDataFrame(geometry=[shapely.Point(348020, 6648060)], crs=osm.crs)
    zones = on.get_stepped_graph_isochrones(
        load_example("graph"), origins=stop, weight_value_cutoff=12, step=2, geometry_type="separate"
    )
    ax = base_map(PALE)
    zones = zones.to_crs(osm.crs).sort_values("time_min", ascending=False)
    zones.plot(ax=ax, column="time_min", cmap="viridis", vmin=0, vmax=12, alpha=0.8, zorder=1)
    draw_point(ax, stop)


def schools():
    services = load_example("services")
    provision = on.get_service_provision(
        buildings=buildings, services=services, distance_matrix=load_example("travel_times"), threshold=10, runs=20
    )
    homes = on.get_provision_buildings(buildings.drop(columns="demand"), provision)
    homes = homes[(buildings["demand"] > 0) & homes.intersects(block.buffer(300))]
    links = on.get_provision_links(buildings, services, provision)
    links = links[links["building_index"].isin(homes.index) & (links["demand"] > 0) & (links["distance"] <= 10)]
    ax = base_map()
    homes.plot(ax=ax, column="provision_value", cmap="RdYlGn", vmin=0, vmax=1, zorder=3)
    links.plot(ax=ax, color="#26415e", alpha=0.25, linewidth=0.45 * np.sqrt(links["demand"]), zorder=4)
    draw_point(ax, services.to_crs(osm.crs).representative_point(), "#1f4e9c")


def noise():
    main = streets[streets["highway"].isin(["primary", "secondary", "tertiary"])].clip(block.buffer(120))
    levels = on.simulate_noise_grid(
        on.get_road_noise(main),
        around,
        None,
        1000,
        ground_absorption=0,
        target_noise_db=45,
        cell_size=6,
        output="receivers",
    )
    draw_raster(base_map(), on.rasterize(levels, "noise_level"), "RdYlGn_r", (45, 75), quiet=45)


def sun():
    hours = on.get_insolation(around, "2026-04-22", territory=territory, cell_size=2)
    draw_raster(base_map(), on.rasterize(hours, "sun_hours"), "inferno", (0, 14))


def view():
    views = on.get_isovist_grid(around, block.buffer(15), view_distance=150, cell_size=4)
    draw_raster(base_map(), on.rasterize(views, "visible_share"), "viridis", (0, 0.3))


def green():
    planted = osm["leisure"].isin(["park", "garden"]) | osm["natural"].isin(["wood", "scrub", "grassland"])
    planted |= osm["landuse"].isin(["grass", "forest", "cemetery", "recreation_ground"])
    greenery = osm[polygons & planted]
    field = on.get_environment_field(
        territory,
        greenery,
        osm[polygons & osm["building"].notna()],
        streets,
        land_cover=load_example("land_cover"),
        water=water,
        railways=osm[lines & osm["railway"].notna()],
        trees=osm[osm["natural"].isin(["tree", "tree_row"])],
    )
    ax = base_map(PALE)
    colors = LinearSegmentedColormap.from_list("environment", ["#d98a80", "#f3e3a1", "#8dbb84"])
    draw_raster(ax, field.score, colors, (-1, 1))
    greenery.plot(ax=ax, color="#5f9a5b", alpha=0.55, zorder=1.5)


MAPS = {"walk": walk, "schools": schools, "noise": noise, "sun": sun, "view": view, "green": green}

if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name in sys.argv[1:] or MAPS:
        MAPS[name]()
        ax = plt.gca()
        ax.set(xlim=(LEFT, LEFT + WIDTH), ylim=(BOTTOM, BOTTOM + HEIGHT), aspect="equal")
        ax.set_axis_off()
        plt.savefig(FOLDER / f"{name}.webp", facecolor=GROUND, pil_kwargs={"quality": 78, "method": 6})
        plt.close()
        print(FOLDER / f"{name}.webp")
