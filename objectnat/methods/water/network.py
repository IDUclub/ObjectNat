"""Estimate flow and hydraulic properties of mapped rivers, lakes and seas."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from objectnat import config
from objectnat.methods.utils.inputs import check_positive, read_area, read_layer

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


def _tag_widths(lines):
    if "width" not in lines:
        return np.full(len(lines), np.nan)
    values = lines.width.astype("string").str.strip().str.replace(",", ".", regex=False)
    number = values.str.extract(r"^([+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:m)?$", expand=False)
    width = pd.to_numeric(number).to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(width) & (width > 0), width, np.nan)


def _validate_parameters(
    runoff, open_water_width, default_width, min_open_water_area, reach_step, snap, catchment_step
):
    check_positive(open_water_width=open_water_width, reach_step=reach_step, snap=snap, catchment_step=catchment_step)
    if not np.isfinite([runoff, min_open_water_area]).all() or min(runoff, min_open_water_area) < 0:
        raise ValueError("runoff and min_open_water_area must be nonnegative and finite")
    if default_width is not None and (not np.isfinite(default_width) or default_width <= 0):
        raise ValueError("default_width must be positive and finite")


def _sea(coastline, domain, lines):
    """Sea polygons, with a warning when rivers lie in them: then the coastline does not close the sea."""
    if coastline.empty:
        return np.empty(0, dtype=object)
    sea = sea_from_coast(coastline.geometry.to_numpy(), domain)
    middle = sh.line_interpolate_point(lines.geometry.array, 0.5, normalized=True)
    drowned = np.unique(sh.STRtree(middle).query(sea, predicate="contains")[1])
    if len(drowned) > len(lines) / 2:
        config.logger.warning("Most waterways lie in the sea: the coastline does not reach the edge of the territory")
    return sea


def _orient(reaches, discharge):
    reverse = discharge < 0
    reaches.loc[reverse, ["u", "v"]] = reaches.loc[reverse, ["v", "u"]].to_numpy()
    reaches.loc[reverse, "geometry"] = sh.reverse(reaches.geometry.array[reverse])


def get_water_network(
    waterways: gpd.GeoDataFrame | None,
    water: gpd.GeoDataFrame | None = None,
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
    max_workers: int | None = None,
) -> WaterNetwork:
    """Build a water network from mapped waterways and water polygons.

    Args:
        waterways: Lines drawn downstream, with optional ``name`` and ``width`` (m). May be None if water or a
            territory with coastline is given.
        water: Water polygons with optional ``mean_depth`` (m).
        territory: Analysis polygon as a GeoDataFrame, GeoSeries or geometry. A bare geometry uses the CRS of the
            first supplied layer of waterways, water or coastline. By default, the convex hull of the waterways
            (or water polygons when there are no waterways) is buffered by 3 km.
        coastline: Directed coastline lines with land on the left.
        runoff: Runoff in litres per second per square kilometre. Typical values are 2–4 in dry steppe,
            6–10 on forest-zone plains (8–10 in the Leningrad region) and 15–40 in mountains and on rainy coasts.
        gauges: Points with known ``discharge`` (m³/s). Corrections are applied in row order.
        open_water_width: Minimum width of a wide inland water body (m).
        default_width: Width (m) where polygons and tags give none. If omitted, hydraulic
            width comes from discharge and the flow solver assumes a width of 6 m.
        min_open_water_area: Minimum area of a wide inland water body (m²).
        reach_step: Maximum spacing between vertices added before connecting reaches (m).
        snap: Base distance used when connecting gaps and river mouths (m).
        catchment_step: Spacing of the land grid used to estimate runoff (m).
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        WaterNetwork: Hydraulics and geometries in the estimated UTM CRS.
    """
    _validate_parameters(runoff, open_water_width, default_width, min_open_water_area, reach_step, snap, catchment_step)
    if max_workers is not None:
        check_positive(max_workers=max_workers)
    layers = {
        name: (
            None
            if frame is None
            or (isinstance(frame, (gpd.GeoDataFrame, gpd.GeoSeries)) and frame.empty and frame.crs is None)
            else read_layer(frame, name, kinds=(kind,))
        )
        for name, frame, kind in (
            ("waterways", waterways, "LineString"),
            ("water", water, "Polygon"),
            ("coastline", coastline, "LineString"),
        )
    }
    main = next((frame for frame in layers.values() if frame is not None), None)
    area = None
    if territory is not None:
        source_crs = main.crs if main is not None else None
        shape = read_area(territory, "territory", shapely_crs=source_crs)
        if shape.is_empty or shape.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("territory must contain a non-empty polygon")
        area_crs = territory.crs if isinstance(territory, (gpd.GeoDataFrame, gpd.GeoSeries)) else source_crs
        area = gpd.GeoSeries([shape], crs=area_crs)
    lines, polygons, coast = (layers[name] for name in ("waterways", "water", "coastline"))
    reference = next((layer for layer in (lines, polygons) if layer is not None and not layer.empty), None)
    if reference is None:
        if area is None or coast is None or coast.empty:
            raise ValueError("Provide waterways, water polygons or a territory with coastline")
        reference = area
    crs = reference.estimate_utm_crs()
    lines, polygons, coast = (
        layer.to_crs(crs).explode(ignore_index=True) if layer is not None else gpd.GeoDataFrame(geometry=[], crs=crs)
        for layer in (lines, polygons, coast)
    )
    lines["_width"] = _tag_widths(lines)
    if area is None:
        geometry = lines.union_all() if len(lines) else polygons.union_all()
        domain = geometry.convex_hull.buffer(3000)
    else:
        domain = area.to_crs(crs).iloc[0]
    sea = _sea(coast, domain, lines)
    merged = dissolve_water(polygons.geometry.to_numpy(), max_workers=max_workers)
    bodies, sea_mask = open_water_polygons(merged, sea, open_width=open_water_width, min_area=min_open_water_area)
    open_water = gpd.GeoDataFrame(
        {"sea": sea_mask, "mean_depth": basin_depths(bodies, polygons)}, geometry=bodies, crs=crs
    )

    border = sh.difference(sh.buffer(domain, 5000), sh.buffer(domain, -2000)) if territory is not None else None
    all_water = (
        dissolve_water(np.r_[polygons.geometry.to_numpy(), sea], max_workers=max_workers) if len(sea) else merged
    )
    nodes, reaches = build_graph(lines, all_water, open_water, border, step=reach_step, snap=snap)
    measured = mapped_widths(reaches, all_water, max_workers=max_workers)
    tagged = reaches.pop("tag_width").to_numpy()
    width = np.where(np.isfinite(measured), measured, tagged)
    reaches["mapped_width"] = np.isfinite(width)
    if default_width is not None:
        width = np.where(np.isfinite(width), width, default_width)
    solver_width = np.where(np.isfinite(width), width, 6).clip(2)
    if isinstance(gauges, (gpd.GeoDataFrame, gpd.GeoSeries)) and gauges.empty:
        gauges = None
    if gauges is not None:
        gauges = read_layer(gauges, "gauges", crs=crs, kinds=("Point",))
        gauges = gauges[gauges.geom_type == "Point"]
        if not gauges.empty:
            if "discharge" not in gauges:
                raise ValueError("gauges must have a 'discharge' column")
            gauges["discharge"] = pd.to_numeric(gauges.discharge, errors="coerce")
            if not np.isfinite(gauges.discharge).all() or (gauges.discharge < 0).any():
                raise ValueError("gauges discharge must be nonnegative and finite")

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
        max_workers=max_workers,
    )
    _orient(reaches, discharge)
    reaches["discharge"] = np.abs(discharge)
    reaches["width"], reaches["depth"], reaches["velocity"], reaches["dispersion"] = hydraulics(discharge, width)
    nodes["outlet"] = outlets
    return WaterNetwork(reaches, nodes, open_water, domain)
