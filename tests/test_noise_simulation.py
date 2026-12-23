import os

import geopandas as gpd
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from matplotlib import pyplot as plt
from shapely import box

from objectnat import calculate_simplified_noise_frame, config, simulate_noise, simulate_noise_grid
from objectnat.methods.noise import get_air_resist_ratio
from tests.conftest import output_dir

logger = config.logger


def test_simulate_noise_passes_the_call_on_to_the_grid(gdf_1point, buildings_data, trees_data):
    with pytest.warns(FutureWarning, match="simulate_noise_grid"):
        old = simulate_noise(
            gdf_1point,
            buildings_data,
            source_noise_db=90,
            geometric_mean_freq_hz=2000,
            standart_absorb_ratio=0.2,
            trees=trees_data,
            tree_resolution=8,
            air_temperature=10,
            target_noise_db=50,
            db_sim_step=2,
            reflection_n=1,
            dead_area_r=5,
            use_parallel=False,
        )
    new = simulate_noise_grid(
        gdf_1point,
        buildings_data,
        90,
        2000,
        standard_absorb_ratio=0.2,
        trees=trees_data,
        air_temperature=10,
        target_noise_db=50,
        db_sim_step=2,
        reflection_n=1,
    )
    assert not old.empty
    assert_geodataframe_equal(old, new)


def test_simulate_noise_keeps_its_input_checks(gdf_1point, buildings_data):
    with pytest.warns(FutureWarning), pytest.raises(ValueError):
        simulate_noise(gdf_1point, buildings_data, source_noise_db=350, geometric_mean_freq_hz=2000)


def test_out_of_range_values(gdf_1point, buildings_data):
    out_of_range_hz = 10
    out_of_range_temperature = 40
    in_middle_hz = 1500
    in_middle_temperature = 15
    res = get_air_resist_ratio(out_of_range_temperature, out_of_range_hz, True)
    logger.info(f"Out of range result: {res}")
    res = get_air_resist_ratio(in_middle_temperature, in_middle_hz, True)
    logger.info(f"Between values result: {res}")
    res = get_air_resist_ratio(in_middle_temperature, 2000, True)
    logger.info(f"Between values result: {res}")
    res = get_air_resist_ratio(10, in_middle_hz, True)
    logger.info(f"Between values result: {res}")


@pytest.mark.network
def test_noise_frame_calculator(gdf_1point, buildings_data, intermodal_osm_1114252_edges_gdf):
    local_crs = buildings_data.estimate_utm_crs()
    buildings_data = buildings_data.to_crs(local_crs)
    intermodal_osm_1114252_edges_gdf = intermodal_osm_1114252_edges_gdf[
        ~intermodal_osm_1114252_edges_gdf["type"].isin(["walk", "boarding"])
    ]
    intermodal_osm_1114252_edges_gdf = intermodal_osm_1114252_edges_gdf.to_crs(local_crs)
    gdf_1point = gdf_1point.to_crs(local_crs)

    minx, miny, maxx, maxy = gdf_1point.buffer(250).total_bounds
    buffer_territory = box(minx, miny, maxx, maxy)

    builds_in_buffer = buildings_data.clip(buffer_territory, keep_geom_type=True)

    sample_size = max(1, int(0.02 * len(builds_in_buffer)))
    # Случайная выборка
    sampled_buildings = builds_in_buffer.sample(n=sample_size, random_state=42)
    sampled_buildings["source_noise_db"] = 90

    graph_in_buffer = intermodal_osm_1114252_edges_gdf.clip(buffer_territory, keep_geom_type=True)
    graph_in_buffer["source_noise_db"] = 75

    gdf_1point["source_noise_db"] = 95
    noise_sources = pd.concat([gdf_1point, graph_in_buffer, sampled_buildings], ignore_index=True)
    noise_sources["geometric_mean_freq_hz"] = 2000
    noise_frame = calculate_simplified_noise_frame(noise_sources, buildings_data, 20)
    assert isinstance(noise_frame, gpd.GeoDataFrame)
    assert not noise_frame.empty
    assert "geometry" in noise_frame.columns
    assert "noise_level" in noise_frame.columns
    assert noise_frame["noise_level"].max() <= noise_sources["source_noise_db"].max()
    assert noise_frame["noise_level"].min() >= 40
    assert noise_frame.crs == noise_frame.crs

    plot_simulation_result(
        result_gdf=noise_frame,
        source_points=noise_sources,
        buildings=buildings_data,
        trees=gpd.GeoDataFrame(),
        source_db_range=(95, 40),
        reflection_n="No reflections",
        frequency_desc=2000,
        output_filename="noise_frame",
        image_title="Noise frame (from roads,points,buildings)",
    )


def plot_simulation_result(
    result_gdf,
    source_points,
    buildings,
    trees,
    source_db_range,
    reflection_n,
    frequency_desc,
    output_filename,
    image_title="Noise propagation",
):

    source_db, target_db = source_db_range
    local_crs = result_gdf.estimate_utm_crs()
    fig, ax = plt.subplots(figsize=(12, 10))
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

    minx, miny, maxx, maxy = result_gdf.to_crs(local_crs).total_bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)

    result_gdf.to_crs(local_crs).plot(
        ax=ax,
        column="noise_level",
        cmap="RdYlGn_r",
        legend=True,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.1,
        vmin=30,
        vmax=100,
        legend_kwds={"label": "Noise level, Decibels", "shrink": 0.5},
    )

    buildings.to_crs(local_crs).plot(ax=ax, facecolor="gray", edgecolor="black", linewidth=0.5, label="Buildings")
    if len(trees) > 0:
        trees.to_crs(local_crs).plot(ax=ax, edgecolor="green", facecolor="none", linewidth=1.5, label="Trees")
    source_points.to_crs(local_crs).plot(ax=ax, color="red", markersize=10, label="Noise sources")

    ax.set_title(
        f"{image_title} {source_db}dB -> {target_db}dB\n"
        f"Frequency: {frequency_desc}, Reflection count: {reflection_n}, Temperature: 20°C"
    )
    ax.legend()
    ax.set_axis_off()

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
