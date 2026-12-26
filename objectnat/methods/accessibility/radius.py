import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from objectnat.methods.utils.inputs import check_positive, legacy_arguments, read_area, read_layer


@legacy_arguments(renamed={"gdf_from": "destinations"})
def get_radius_coverage(
    destinations: gpd.GeoDataFrame | gpd.GeoSeries,
    radius: float,
    resolution: int = 32,
    *,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
) -> gpd.GeoDataFrame:
    """
    Calculate radius-based coverage zones using Voronoi polygons.

    This is a graph-free coverage: zones are built purely from the service
    points, a fixed radius and a Voronoi partition, with no network involved.

    Args:
        destinations (GeoDataFrame or GeoSeries):
            Service locations for which coverage zones are calculated. Non-point features contribute their vertices.

        radius (float):
            Maximum coverage radius in metres.

        mask (GeoDataFrame, GeoSeries or shapely geometry, optional):
            Clip to this polygon. Bare geometries use the CRS of destinations.

        resolution (int):
            Number of segments per quarter circle of the buffers (default 32).

    Returns:
        gpd.GeoDataFrame:
            Smoothed coverage zones, one polygon per point, in the CRS of ``destinations``.

    Notes:
        - The calculation runs in a local UTM zone, so ``radius`` is in metres.
        - The zones are smoothed by a slight inward and outward buffer, which rounds their corners.
    """
    check_positive(radius=radius, resolution=resolution)
    destinations = read_layer(destinations, "destinations")
    original_crs = destinations.crs
    local_crs = original_crs if destinations.empty else destinations.estimate_utm_crs()
    mask_geom = read_area(mask, "mask", shapely_crs=original_crs, crs=original_crs) if mask is not None else None
    destinations = destinations.to_crs(local_crs)
    bounds = destinations.buffer(radius).union_all()
    cells = destinations.geometry if destinations.empty else destinations.voronoi_polygons()
    if not destinations.empty:
        cells = gpd.GeoSeries([bounds], crs=local_crs) if cells.empty else cells.clip(bounds, keep_geom_type=True)
    coverage = gpd.GeoDataFrame(geometry=cells).sjoin(destinations)
    smoothing = np.power(coverage.area, 1 / 3)
    inner = shapely.buffer(coverage.geometry.array, -smoothing.to_numpy(), quad_segs=1, join_style="mitre")
    coverage.geometry = shapely.buffer(inner, smoothing.to_numpy() * 0.9, quad_segs=resolution)
    coverage = coverage[~coverage.geometry.is_empty].to_crs(original_crs)
    if mask_geom is not None:
        coverage = coverage.clip(mask_geom, keep_geom_type=True)
    return coverage
