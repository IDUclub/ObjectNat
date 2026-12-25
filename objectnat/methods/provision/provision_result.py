from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from objectnat import config
from objectnat.methods.utils.inputs import legacy_arguments, read_layer

from ._matrix import _lookup_distances, _to_coo

logger = config.logger


@dataclass(slots=True)
class ProvisionResult:
    """
    Result of a service provision calculation.

    Attributes:
        flow:
            Sparse building-service allocation matrix. Rows match building
            indices, columns match service indices, and non-zero values are
            allocated demand units.
        demand_rows:
            Per-building metrics indexed like ``flow.index``. Includes original
            demand, remaining demand, supplied demand within/beyond the
            threshold, the cost to the nearest service, the flow-weighted mean cost and
            provision value.
        capacity_rows:
            Per-service metrics indexed like ``flow.columns``. Includes
            original capacity, remaining capacity, carried capacity
            within/beyond the threshold, and total service load.
        distance_matrix:
            Aligned OD cost matrix used for the calculation (dense, or pandas
            sparse when a sparse matrix was passed). Its index and columns
            must match ``flow``.
        threshold:
            Normative distance or time threshold used to split flows into
            within-threshold and beyond-threshold metrics.
    """

    flow: pd.DataFrame
    demand_rows: pd.DataFrame
    capacity_rows: pd.DataFrame
    distance_matrix: pd.DataFrame
    threshold: float


def _validate_provision_result(provision_result: ProvisionResult) -> None:
    if not isinstance(provision_result, ProvisionResult):
        raise TypeError(f"provision_result must be ProvisionResult, got {type(provision_result).__name__}")
    if provision_result.flow.index.has_duplicates:
        raise ValueError("provision_result.flow.index must be unique")
    if provision_result.flow.columns.has_duplicates:
        raise ValueError("provision_result.flow.columns must be unique")
    if provision_result.demand_rows.index.has_duplicates:
        raise ValueError("provision_result.demand_rows.index must be unique")
    if provision_result.capacity_rows.index.has_duplicates:
        raise ValueError("provision_result.capacity_rows.index must be unique")
    if not provision_result.flow.index.equals(provision_result.distance_matrix.index):
        raise ValueError("provision_result.flow.index must match provision_result.distance_matrix.index")
    if not provision_result.flow.columns.equals(provision_result.distance_matrix.columns):
        raise ValueError("provision_result.flow.columns must match provision_result.distance_matrix.columns")


def _drop_overwritten_columns(df: gpd.GeoDataFrame | pd.DataFrame, columns_to_join: pd.Index, df_name: str):
    overwritten_columns = df.columns.intersection(columns_to_join)
    if overwritten_columns.empty:
        return df

    logger.warning(
        f"{df_name} already contains provision columns that will be overwritten: {overwritten_columns.tolist()}"
    )
    return df.drop(columns=overwritten_columns)


@legacy_arguments(renamed={"buildings_gdf": "buildings"})
def get_provision_buildings(
    buildings: gpd.GeoDataFrame | pd.DataFrame,
    provision_result: ProvisionResult,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Join provision demand metrics to buildings.

    Existing columns with the same names as provision metrics are dropped and
    replaced. The returned object preserves the input type and index.

    Args:
        buildings: Input rows indexed by building id. Geometry is optional.
        provision_result: Allocation with metrics to join by id.
    """
    if isinstance(buildings, (gpd.GeoDataFrame, gpd.GeoSeries)):
        buildings = read_layer(buildings, "buildings")
    elif not isinstance(buildings, pd.DataFrame):
        raise TypeError(f"buildings must be DataFrame or GeoDataFrame, got {type(buildings).__name__}")
    _validate_provision_result(provision_result)
    buildings = _drop_overwritten_columns(buildings, provision_result.demand_rows.columns, "buildings")
    return buildings.join(provision_result.demand_rows, how="left")


@legacy_arguments(renamed={"services_gdf": "services"})
def get_provision_services(
    services: gpd.GeoDataFrame | pd.DataFrame,
    provision_result: ProvisionResult,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """
    Join provision capacity metrics to services.

    Existing columns with the same names as provision metrics are dropped and
    replaced. The returned object preserves the input type and index.

    Args:
        services: Input rows indexed by service id. Geometry is optional.
        provision_result: Allocation with metrics to join by id.
    """
    if isinstance(services, (gpd.GeoDataFrame, gpd.GeoSeries)):
        services = read_layer(services, "services")
    elif not isinstance(services, pd.DataFrame):
        raise TypeError(f"services must be DataFrame or GeoDataFrame, got {type(services).__name__}")
    _validate_provision_result(provision_result)
    services = _drop_overwritten_columns(services, provision_result.capacity_rows.columns, "services")
    return services.join(provision_result.capacity_rows, how="left")


@legacy_arguments(renamed={"buildings_gdf": "buildings", "services_gdf": "services"})
def get_provision_links(
    buildings: gpd.GeoDataFrame,
    services: gpd.GeoDataFrame,
    provision_result: ProvisionResult,
) -> gpd.GeoDataFrame:
    """
    Build building-service link geometries from non-zero provision flows.

    Args:
        buildings: Building geometries indexed by the building ids of the provision result.
        services: Service geometries indexed by service id, in any CRS.
        provision_result: Allocation with building-to-service flows.

    Returns:
        Links in the buildings CRS. Pairs missing from either input table are omitted.
    """
    buildings = read_layer(buildings, "buildings")
    services = read_layer(services, "services", crs=buildings.crs)
    _validate_provision_result(provision_result)

    if buildings.index.has_duplicates:
        raise ValueError("buildings.index must be unique")
    if services.index.has_duplicates:
        raise ValueError("services.index must be unique")

    flow_coo = _to_coo(provision_result.flow)
    if flow_coo.nnz == 0:
        logger.warning(
            "Unable to create provision links - no demand could be matched with service locations. "
            "This is likely because either demand or capacity is zero, or no services are reachable."
        )
    building_points = buildings.representative_point()
    service_points = services.representative_point()
    building_labels = provision_result.flow.index.to_numpy()[flow_coo.row]
    service_labels = provision_result.flow.columns.to_numpy()[flow_coo.col]
    distance_values = _lookup_distances(provision_result.distance_matrix, flow_coo.row, flow_coo.col)

    links = pd.DataFrame(
        {
            "building_index": building_labels,
            "service_index": service_labels,
            "demand": flow_coo.data.astype(int),
            "distance": distance_values.round(2),
        }
    )
    links = links[(links["building_index"].isin(buildings.index)) & (links["service_index"].isin(services.index))]
    start = shapely.get_coordinates(building_points.loc[links["building_index"]].values)
    end = shapely.get_coordinates(service_points.loc[links["service_index"]].values)
    links["geometry"] = shapely.linestrings(np.stack([start, end], axis=1))
    return gpd.GeoDataFrame(links, geometry="geometry", crs=buildings.crs)
