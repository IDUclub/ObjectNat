"""Estimate flow and hydraulic properties of mapped rivers, lakes and seas."""

import warnings
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from ._basins import basin_depths, dissolve_water, open_water_polygons, sea_from_coast
from ._discharge import discharges, hydraulics, mapped_widths
from ._graph import build_graph


@dataclass(frozen=True)
class WaterNetwork:
    """Waterways and open water in a shared UTM CRS.

    Attributes:
        reaches: Flow-oriented lines with upstream and downstream node indices and their
            length (m), width and depth (m), velocity (m/s), discharge (m³/s) and dispersion (m²/s).
            The ``kind`` is mapped, lake or gap, and ``mapped_width`` marks widths from polygons or tags.
        nodes: Indexed points. The ``body`` column is the open water index, or -1 for river nodes.
        open_water: Lake and sea polygons with ``sea`` and ``mean_depth`` (m) columns.
        territory: Domain used to close the sea and find border outlets.
    """

    reaches: gpd.GeoDataFrame
    nodes: gpd.GeoDataFrame
    open_water: gpd.GeoDataFrame
    territory: BaseGeometry

    @property
    def crs(self) -> CRS:
        """Projected CRS of network geometries."""
        return self.reaches.crs


def _project(frame, crs):
    return frame.set_crs(crs) if frame.empty and frame.crs is None else frame.to_crs(crs)


def _parts(frame, crs, kind):
    projected = _project(frame, crs).explode(ignore_index=True)
    geometry = projected.geometry
    return projected[(geometry.geom_type == kind) & ~geometry.is_empty].reset_index(drop=True)


def _tag_widths(lines):
    if "width" not in lines:
        return np.full(len(lines), np.nan)
    values = lines.width.astype("string").str.strip().str.replace(",", ".", regex=False)
    number = values.str.extract(r"^([+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:m)?$", expand=False)
    width = pd.to_numeric(number).to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(width) & (width > 0), width, np.nan)


def _project_territory(territory, lines, bodies, source_crs):
    if territory is None:
        geometry = lines.union_all() if len(lines) else bodies.union_all()
        if geometry.is_empty:
            raise ValueError("Provide waterways, water polygons or a territory")
        return geometry.convex_hull.buffer(3000)
    if isinstance(territory, BaseGeometry):
        territory = gpd.GeoSeries([territory], crs=source_crs)
    if isinstance(territory, gpd.GeoDataFrame):
        territory = territory.geometry
    polygon = territory.to_crs(lines.crs).union_all()
    if polygon.is_empty or polygon.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("territory must contain a nonempty polygon")
    return sh.make_valid(polygon)


def _local_crs(waterways, water, territory, coastline):
    for frame in (waterways, water, territory, coastline):
        if isinstance(frame, (gpd.GeoDataFrame, gpd.GeoSeries)) and not frame.empty:
            return frame.estimate_utm_crs()
    if isinstance(territory, BaseGeometry):
        return gpd.GeoSeries([territory], crs=waterways.crs).estimate_utm_crs()
    raise ValueError("Provide waterways, water polygons or a territory")


def _validate_parameters(
    runoff, open_water_width, default_width, min_open_water_area, reach_step, snap, catchment_step
):
    values = np.array([open_water_width, reach_step, snap, catchment_step], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("open_water_width, reach_step, snap and catchment_step must be positive and finite")
    if not np.isfinite([runoff, min_open_water_area]).all() or min(runoff, min_open_water_area) < 0:
        raise ValueError("runoff and min_open_water_area must be nonnegative and finite")
    if default_width is not None and (not np.isfinite(default_width) or default_width <= 0):
        raise ValueError("default_width must be positive and finite")


def _sea(coastline, domain, lines):
    """Sea polygons, with a warning when rivers lie in them: then the coastline does not close the sea."""
    if coastline is None or coastline.empty:
        return np.empty(0, dtype=object)
    coast = coastline if isinstance(coastline, gpd.GeoSeries) else coastline.geometry
    coast_lines = _parts(coast.to_frame(name="geometry"), lines.crs, "LineString")
    sea = sea_from_coast(coast_lines.geometry.to_numpy(), domain)
    middle = sh.line_interpolate_point(lines.geometry.array, 0.5, normalized=True)
    drowned = np.unique(sh.STRtree(middle).query(sea, predicate="contains")[1])
    if len(drowned) > len(lines) / 2:
        warnings.warn(
            "Most waterways lie in the sea: the coastline does not reach the edge of the territory", stacklevel=3
        )
    return sea


def _orient(reaches, discharge):
    reverse = discharge < 0
    reaches.loc[reverse, ["u", "v"]] = reaches.loc[reverse, ["v", "u"]].to_numpy()
    reaches.loc[reverse, "geometry"] = sh.reverse(reaches.geometry.array[reverse])


def get_water_network(
    waterways: gpd.GeoDataFrame,
    water: gpd.GeoDataFrame,
    *,
    territory: BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | None = None,
    coastline: gpd.GeoDataFrame | gpd.GeoSeries | None = None,
    runoff: float = 8.0,
    gauges: gpd.GeoDataFrame | None = None,
    open_water_width: float = 1000.0,
    default_width: float | None = None,
    min_open_water_area: float = 2e6,
    reach_step: float = 500.0,
    snap: float = 60.0,
    catchment_step: float = 500.0,
) -> WaterNetwork:
    """Build a water network from mapped waterways and water polygons.

    Args:
        waterways: Lines drawn downstream, with optional ``name`` and ``width`` (m).
        water: Water polygons with optional ``mean_depth`` (m).
        territory: Analysis polygon. A bare geometry uses the waterways CRS. The default
            is the waterways' convex hull buffered by 3 km, or the water polygons' hull
            when there are no waterways.
        coastline: Directed coastline lines with land on the left.
        runoff: Runoff in litres per second per square kilometre.
        gauges: Points with known ``discharge`` (m³/s). Corrections are applied in row order.
        open_water_width: Minimum width of a wide inland water body (m).
        default_width: Width (m) where polygons and tags give none. If omitted, hydraulic
            width comes from discharge and the flow solver assumes a width of 6 m.
        min_open_water_area: Minimum area of a wide inland water body (m²).
        reach_step: Maximum spacing between vertices added before connecting reaches (m).
        snap: Base distance used when connecting gaps and river mouths (m).
        catchment_step: Spacing of the land grid used to estimate runoff (m).

    Returns:
        WaterNetwork: Hydraulics and geometries in the estimated UTM CRS.
    """
    _validate_parameters(runoff, open_water_width, default_width, min_open_water_area, reach_step, snap, catchment_step)
    crs = _local_crs(waterways, water, territory, coastline)
    lines = _parts(waterways, crs, "LineString")
    lines["_width"] = _tag_widths(lines)
    # Keep depth tags when repairing and exploding the input polygons.
    depth_input = _project(water, crs).copy()
    depth_input[depth_input.geometry.name] = depth_input.geometry.make_valid()
    polygons = _parts(depth_input, crs, "Polygon")
    domain = _project_territory(territory, lines.geometry, polygons.geometry, waterways.crs)
    sea = _sea(coastline, domain, lines)
    merged = dissolve_water(polygons.geometry.to_numpy())
    bodies, sea_mask = open_water_polygons(merged, sea, open_width=open_water_width, min_area=min_open_water_area)
    open_water = gpd.GeoDataFrame(
        {"sea": sea_mask, "mean_depth": basin_depths(bodies, polygons)}, geometry=bodies, crs=crs
    )

    border = sh.difference(sh.buffer(domain, 5000), sh.buffer(domain, -2000)) if territory is not None else None
    all_water = dissolve_water(np.r_[polygons.geometry.to_numpy(), sea]) if len(sea) else merged
    nodes, reaches = build_graph(lines, all_water, open_water, border, step=reach_step, snap=snap)
    measured = mapped_widths(reaches, all_water)
    tagged = reaches.pop("tag_width").to_numpy()
    width = np.where(np.isfinite(measured), measured, tagged)
    reaches["mapped_width"] = np.isfinite(width)
    if default_width is not None:
        width = np.where(np.isfinite(width), width, default_width)
    solver_width = np.where(np.isfinite(width), width, 6).clip(2)
    if gauges is not None and not gauges.empty:
        gauges = gauges.to_crs(crs).copy()
        gauges["discharge"] = pd.to_numeric(gauges.discharge)
        if not np.isfinite(gauges.discharge).all() or (gauges.discharge < 0).any():
            raise ValueError("Gauge discharge must be nonnegative and finite")
        if not (gauges.geometry.geom_type == "Point").all() or gauges.geometry.is_empty.any():
            raise ValueError("Gauge geometries must be nonempty points")

    land = sh.difference(sh.simplify(sh.buffer(domain, 12000), 300), sh.union_all(bodies))
    discharge, outlets = discharges(
        nodes,
        reaches,
        land,
        runoff=runoff,
        gauges=gauges,
        widths=solver_width,
        border=border,
        catchment_step=catchment_step,
    )
    _orient(reaches, discharge)
    reaches["discharge"] = np.abs(discharge)
    reaches["width"], reaches["depth"], reaches["velocity"], reaches["dispersion"] = hydraulics(discharge, width)
    nodes["outlet"] = outlets
    return WaterNetwork(reaches, nodes, open_water, domain)
