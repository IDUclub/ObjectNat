"""Simulate transport of a spill through rivers and open water."""

from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh

from objectnat import config
from objectnat._rust import water_transport  # pylint: disable=no-name-in-module
from objectnat.methods.utils.inputs import check_positive, read_layer
from objectnat.methods.utils.raster import Raster

from ._cells import BasinCells, GridOptions, assemble, locate_spills
from .network import WaterNetwork

_SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class OpenWaterSpill:
    """Spill rasters for one open water body.

    Attributes:
        peak: Peak concentration (mg/L).
        arrival_time: First threshold crossing (hours), with NaN where it was never reached.
        current_x: Depth-averaged eastward current (m/s).
        current_y: Depth-averaged northward current (m/s).
    """

    peak: Raster
    arrival_time: Raster
    current_x: Raster
    current_y: Raster


@dataclass(frozen=True)
class SpillResult:
    """River and basin results in the network CRS.

    Attributes:
        reaches: River cells reached by the spill, with peak concentration (mg/L), time
            of peak and arrival (hours), and dose (mg/L × hours).
        open_water: Rasters keyed by the open water index in the network.
        frames: Concentrations by requested hour, as pairs of arrays for river cells
            and dictionaries of basin rasters.
        balance: Released, remaining, decayed and exported mass (kg).
        summary: Time step (seconds), number of steps, and total and river cell counts.
    """

    reaches: gpd.GeoDataFrame
    open_water: dict[int, OpenWaterSpill]
    frames: dict[float, tuple[np.ndarray, dict[int, Raster]]] = field(repr=False)
    balance: dict[str, float]
    summary: dict[str, float | int]

    def at(self, hour: float) -> tuple[gpd.GeoDataFrame, dict[int, Raster]]:
        """Return river concentrations and basin rasters (mg/L) for a requested hour."""
        river, basins = self.frames[hour]
        return self.reaches.assign(concentration=river), basins


def _raster(basin: BasinCells, values, crs):
    grid = basin.grid
    array = np.full(grid.wet.shape, np.nan)
    array[grid.wet] = values
    north = grid.y0 + grid.step * array.shape[0]
    return Raster(array[::-1].copy(), (grid.step, 0, grid.x0, 0, -grid.step, north), crs)


def _basin_result(basin, peak, arrival, crs):
    grid = basin.grid
    east = (grid.qx + np.pad(grid.qx[:, 1:], ((0, 0), (0, 1)))) * 0.5
    north = (grid.qy + np.pad(grid.qy[1:], ((0, 1), (0, 0)))) * 0.5
    area = grid.step * grid.depth[grid.wet]
    return OpenWaterSpill(
        _raster(basin, peak[basin.cells], crs),
        _raster(basin, arrival[basin.cells], crs),
        _raster(basin, east[grid.wet] / area, crs),
        _raster(basin, north[grid.wet] / area, crs),
    )


def _release_data(network, spills, max_distance):
    spills = read_layer(spills, "spills", crs=network.crs, kinds=("Point",))
    spills = spills[spills.geom_type == "Point"]
    if spills.empty:
        raise ValueError("spills must contain at least one point")
    if "mass" not in spills:
        raise ValueError("spills must have a 'mass' column")
    points = spills.geometry.array
    reach, body, distance = locate_spills(network, points)
    keep = distance <= max_distance
    if not keep.all():
        config.logger.warning(f"Skipped {(~keep).sum()} spill(s) farther than max_distance from water")
    if not keep.any():
        raise ValueError("No spills are within max_distance of water")

    data = spills.loc[keep]
    mass = pd.to_numeric(data.mass, errors="coerce").to_numpy(dtype=float)
    start = pd.to_numeric(data["start"]).fillna(0).to_numpy(dtype=float) if "start" in data else np.zeros(len(data))
    span = (
        pd.to_numeric(data["release_duration"]).fillna(0).to_numpy(dtype=float)
        if "release_duration" in data
        else np.zeros(len(data))
    )
    release = np.column_stack([start * _SECONDS_PER_HOUR, (start + span) * _SECONDS_PER_HOUR, mass * 1000])
    if not np.isfinite(release).all() or (start < 0).any() or (span < 0).any() or (mass < 0).any():
        raise ValueError("spills mass, start and release_duration must be nonnegative and finite")
    return points[keep], reach[keep], body[keep], release


def _release_cells(cells, points, reaches, bodies, fractions):
    indices = []
    for point, reach, body, fraction in zip(points, reaches, bodies, fractions):
        if body >= 0:
            basin = cells.basins[body]
            indices.append(basin.offset + basin.grid.nearest(point))
        else:
            indices.append(cells.river.locate(reach, fraction))
    return np.asarray(indices, dtype=np.int64)


def _run_transport(
    cells, release_cells, release, *, seconds, river_cell_size, hours, half_life, threshold, max_workers
):
    dt, steps = cells.time_step(seconds, river_cell_size)
    requested = {hour: min(steps, max(1, round(hour * _SECONDS_PER_HOUR / dt))) for hour in hours if hour}
    frame_steps = sorted(set(requested.values()))
    decay = np.log(2) / (half_life * _SECONDS_PER_HOUR) if half_life is not None else 0.0
    stats, snapshots, _, balance = water_transport(
        cells.volume,
        cells.sides,
        cells.flow,
        cells.mixing,
        cells.behind,
        release_cells,
        release,
        decay,
        dt,
        steps,
        frame_steps,
        [],
        threshold,
        True,
        n_threads=max_workers,
    )
    by_step = dict(zip(frame_steps, snapshots))
    concentrations = {hour: by_step[step] for hour, step in requested.items()}
    if 0 in hours:
        concentrations[0] = np.zeros(len(cells.volume), dtype=np.float32)
    summary = {"dt": dt, "steps": steps, "cells": len(cells.volume), "river_cells": int(cells.river.offsets[-1])}
    return (
        stats,
        concentrations,
        {key: value / 1000 for key, value in zip(("released", "remaining", "decayed", "left"), balance)},
        summary,
    )


def _result(network, cells, stats, concentrations, balance, summary):
    peak, when, arrival, dose = stats
    when, arrival, dose = when / _SECONDS_PER_HOUR, arrival / _SECONDS_PER_HOUR, dose / _SECONDS_PER_HOUR
    river_ids = np.flatnonzero(peak[: cells.river.offsets[-1]] > 0)
    reach_ids = cells.river.reaches[cells.river.owner[river_ids]]
    river = network.reaches.iloc[reach_ids].reset_index(drop=True)
    river["reach"] = reach_ids
    river["peak"], river["peak_time"] = peak[river_ids], when[river_ids]
    river["arrival_time"], river["dose"] = arrival[river_ids], dose[river_ids]
    river = river.set_geometry(cells.river.geometries(network.reaches, river_ids), crs=network.crs)
    river["length_meter"] = river.geometry.length
    wet = {key: basin for key, basin in cells.basins.items() if (peak[basin.cells] > 0).any()}
    basins = {key: _basin_result(basin, peak, arrival, network.crs) for key, basin in wet.items()}
    frames = {
        hour: (values[river_ids], {key: _raster(basin, values[basin.cells], network.crs) for key, basin in wet.items()})
        for hour, values in sorted(concentrations.items())
    }
    return SpillResult(river, basins, frames, balance, summary)


def _grid_options(network, wind_speed, wind_direction, floating, cell_size, mixed_layer, max_workers):
    direction = np.radians(wind_direction)
    wind = -wind_speed * np.array([np.sin(direction), np.cos(direction)])
    centroid = gpd.GeoSeries([network.territory.centroid], crs=network.crs).to_crs(4326).iloc[0]
    coriolis = 2 * 7.2921e-5 * np.sin(np.radians(centroid.y))
    return GridOptions(wind, floating, coriolis, cell_size, mixed_layer, max_workers)


def simulate_spill(
    network: WaterNetwork,
    spills: gpd.GeoDataFrame,
    *,
    duration: float,
    wind_speed: float = 0.0,
    wind_direction: float = 0.0,
    floating: bool = False,
    half_life: float | None = None,
    threshold: float = 0.001,
    frames: tuple[float, ...] = (),
    river_cell_size: float = 250.0,
    cell_size: float | None = None,
    mixed_layer: float = 20.0,
    max_distance: float = 500.0,
    max_workers: int | None = None,
) -> SpillResult:
    """Simulate advection, mixing and decay after one or more releases in water.

    Args:
        network: Water network with reaches oriented along the flow.
        spills: Points with ``mass`` (kg) and optional ``start`` and ``release_duration`` (hours).
            The default is an instantaneous release at hour zero.
        duration: Simulation duration (hours).
        wind_speed: Wind speed (m/s).
        wind_direction: Direction the wind blows from (degrees clockwise from north).
        floating: Add surface drift at 3 percent of wind speed.
        half_life: Exponential decay half-life (hours). Omit for conservative transport.
        threshold: Concentration used to measure arrival (mg/L).
        frames: Hours to save, rounded to the nearest simulated time step.
        river_cell_size: Target minimum length of full river cells (m).
        cell_size: Cell size of the open-water rasters (m). By default, use 100, 250 or
            500 m depending on the basin area.
        mixed_layer: Maximum thickness of the modeled water column (m).
        max_distance: Maximum distance from mapped water for a spill point (m).
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        SpillResult: River cells, basin rasters, optional snapshots and the mass balance.

    Raises:
        ValueError: If the model parameters are invalid or no spill can be placed on water.
    """
    check_positive(duration=duration, threshold=threshold, river_cell_size=river_cell_size, mixed_layer=mixed_layer)
    for name, value in (("half_life", half_life), ("cell_size", cell_size), ("max_workers", max_workers)):
        if value is not None:
            check_positive(**{name: value})
    if not np.isfinite([wind_speed, wind_direction, max_distance]).all() or min(wind_speed, max_distance) < 0:
        raise ValueError("Wind parameters and max_distance must be finite, with nonnegative speed and distance")
    hours = tuple(float(hour) for hour in frames)
    if any(not np.isfinite(hour) or not 0 <= hour <= duration for hour in hours):
        raise ValueError("Frame hours must be between zero and the simulation duration")

    points, reaches, bodies, release = _release_data(network, spills, max_distance)
    seconds = duration * _SECONDS_PER_HOUR
    options = _grid_options(network, wind_speed, wind_direction, floating, cell_size, mixed_layer, max_workers)
    on_river = reaches >= 0
    fractions = np.zeros(len(points))
    fractions[on_river] = sh.line_locate_point(
        network.reaches.geometry.array[reaches[on_river]], points[on_river], normalized=True
    )
    cells = assemble(
        network, reaches, bodies, fractions[on_river], seconds=seconds, step=river_cell_size, options=options
    )
    indices = _release_cells(cells, points, reaches, bodies, fractions)
    transport = _run_transport(
        cells,
        indices,
        release,
        seconds=seconds,
        river_cell_size=river_cell_size,
        hours=hours,
        half_life=half_life,
        threshold=threshold,
        max_workers=max_workers,
    )
    return _result(network, cells, *transport)
