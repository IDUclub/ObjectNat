import geopandas as gpd
import pandas as pd
from shapely.geometry.base import BaseGeometry

from objectnat.methods.utils.inputs import legacy_arguments, read_area, read_layer

from .provision_calculating import calculate_provision, recalculate_provision
from .provision_result import ProvisionResult


@legacy_arguments(renamed={"buildings_demand_column": "demand_column", "services_capacity_column": "capacity_column"})
def get_service_provision(
    *,
    buildings: pd.DataFrame | gpd.GeoSeries,
    distance_matrix: pd.DataFrame,
    services: pd.DataFrame | gpd.GeoSeries,
    threshold: float,
    demand_column: str = "demand",
    capacity_column: str = "capacity",
    seed: int = 0,
    runs: int = 1,
    max_workers: int | None = None,
) -> ProvisionResult:
    """
    Compute service provision between demand locations and service facilities.

    The function implements a **gravity-based allocation model**: service capacity is
    distributed across nearby demand points with weights that **decay with the square
    of distance (or generalized cost)**. Closer buildings receive proportionally
    higher shares of the available capacity. Only building-service pairs within
    ``3 * threshold`` take part in the allocation, which runs in ObjectNat's Rust
    extension over those pairs only.

    Args:
        buildings:
            Table of demand locations with a unique index. Must include a numeric demand column.
        distance_matrix:
            OD cost matrix where rows are ``buildings.index`` and columns are
            ``services.index``. Units must match ``threshold``. Either a dense
            DataFrame (``inf``/``NaN`` = unreachable) or, for large areas, a pandas
            sparse DataFrame (``SparseDtype`` with a ``NaN`` or ``inf`` fill value)
            that stores only the reachable pairs.
        services:
            Table of service facilities with a unique index. Must include a numeric capacity column.
        threshold:
            Normative cost threshold. Units are the same as in ``distance_matrix``.
        demand_column:
            Column name of building demand values. Default is ``"demand"``.
        capacity_column:
            Column name of service capacity values. Default is ``"capacity"``.
        seed:
            Seed of the random draws in the allocation. A fixed seed yields
            reproducible results (independent of the number of CPU cores); vary it
            to sample alternative allocations. Default is ``0``.
        runs:
            Number of allocations to average, with the seeds ``seed``, ``seed + 1``, ... One allocation is one
            possible distribution of people, and the provision of a single building changes from draw to draw;
            the mean of 20 or more shows what is expected. Flows and people then have fractions. Default is ``1``.

        max_workers:
            Number of worker threads in the allocation. None uses all cores.

    Examples:
        >>> distance_matrix = iduedu.od_matrix(
        ...     graph, gdf_origins=buildings, gdf_destinations=services, weight="time_min"
        ... )

    Returns:
        ProvisionResult:
            Dataclass with a sparse building-service flow matrix, building metrics,
            service metrics, the aligned distance matrix, and the provision threshold.
    """
    if isinstance(buildings, (gpd.GeoDataFrame, gpd.GeoSeries)):
        buildings = read_layer(buildings, "buildings")
    if isinstance(services, (gpd.GeoDataFrame, gpd.GeoSeries)):
        services = read_layer(services, "services")
    return calculate_provision(
        buildings=buildings,
        services=services,
        distance_matrix=distance_matrix,
        threshold=threshold,
        demand_column=demand_column,
        capacity_column=capacity_column,
        seed=seed,
        runs=runs,
        max_workers=max_workers,
    )


@legacy_arguments(renamed={"selection_zone": "mask"})
def clip_provision(
    buildings: gpd.GeoDataFrame,
    services: gpd.GeoDataFrame,
    links: gpd.GeoDataFrame,
    mask: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Keep buildings intersecting the mask, their provision links, and the services referenced by those links.

    Args:
        buildings: Buildings, indexed by building id.
        services: Services, indexed by service id.
        links: Links with building_index and service_index columns.
        mask: Polygon in any CRS. Bare shapely geometries use the CRS of buildings.

    Returns:
        The selected buildings, services and links, each in its input CRS.
    """
    buildings = read_layer(buildings, "buildings")
    services = read_layer(services, "services")
    links = read_layer(links, "links", kinds=("LineString",))
    mask_geom = read_area(mask, "mask", shapely_crs=buildings.crs, crs=buildings.crs)
    for column in ("building_index", "service_index"):
        if column not in links:
            raise ValueError(f"links must have a {column!r} column")
    buildings = buildings.loc[buildings.intersects(mask_geom)]
    links = links.loc[links["building_index"].isin(buildings.index)]
    services = services.loc[services.index.isin(links["service_index"])]
    return buildings, services, links


@legacy_arguments(renamed={"new_max_dist": "threshold"})
def recalculate_links(provision_result: ProvisionResult, threshold: float) -> ProvisionResult:
    """
    Remove links with costs above a stricter limit and recompute the aggregates without redistributing demand.

    Args:
        provision_result: Existing service provision.
        threshold: Maximum cost of the links to keep, in the units of the distance matrix.
    """
    return recalculate_provision(provision_result, threshold)
