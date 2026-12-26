"""Exhaust emissions of roads from traffic."""

import geopandas as gpd
import numpy as np
import pandas as pd

from objectnat.methods.utils.inputs import read_layer

# Vehicles a day on one OSM line of a road class. Rough: use counts where they exist.
_VEHICLES = {
    "motorway": 45_000,
    "trunk": 20_000,
    "primary": 14_000,
    "secondary": 8_000,
    "tertiary": 4_000,
}
_LINK_SHARE = 0.3  # of the traffic of the main road on a ramp
_HEAVY = {"motorway": 0.12, "trunk": 0.10}
_OTHER_HEAVY = 0.05
_TUNNELS = ("yes", "building_passage", "true", "1")


def get_road_emissions(
    roads: gpd.GeoDataFrame,
    *,
    vehicles_column: str | None = None,
    heavy_column: str | None = None,
    class_column: str = "highway",
    vehicles: dict[str, float] | None = None,
    light_factor: float = 0.4,
    heavy_factor: float = 2.5,
) -> gpd.GeoDataFrame:
    """
    Estimate the emission of every road from its traffic.

    The emission is the number of vehicles a day times what one vehicle emits per kilometre. Give counted or modelled
    traffic in ``vehicles_column``. Without it, typical traffic of the OpenStreetMap road class is assumed: it shows
    where the busy roads are, but the level may be wrong by a factor of 2-3 (in Berlin the sum came out 2.7 times too
    high), so scale the result to a known total of the city if there is one.

    Args:
        roads: Road lines.
        vehicles_column: Column with vehicles a day (all of them), in the direction or directions the line stands for.
            Roads without a value get the typical traffic of their class.
        heavy_column: Column with heavy vehicles (over 3.5 t, buses) a day. Default: 12% on motorways, 10% on trunk
            roads, 5% on others.
        class_column: Column with the OpenStreetMap ``highway`` class.
        vehicles: Vehicles a day by road class, instead of the built-in values. Classes it does not have get none.
        light_factor, heavy_factor: Emission of one light and one heavy vehicle, g/km. Defaults are round values of
            nitrogen oxides (as NO2) for a European fleet of the early 2020s.

    Returns:
        Copy of ``roads`` with the columns ``vehicles`` (a day) and ``emission`` (kg per km of road a day). Roads in
        tunnels (column ``tunnel``) emit nothing: their exhaust leaves at the portals.

    Examples:
        >>> roads = get_road_emissions(roads, vehicles_column="aadt")
        >>> pollution = simulate_air_pollution(roads, weather, buildings=buildings)
    """
    roads = read_layer(roads, "roads", kinds=("LineString",))
    for column in (vehicles_column, heavy_column):
        if column is not None and column not in roads.columns:
            raise ValueError(f"roads have no column {column!r}")
    if vehicles_column is None and class_column not in roads.columns:
        raise ValueError(f"roads have no column {class_column!r}; pass vehicles_column or class_column")
    if light_factor < 0 or heavy_factor < 0:
        raise ValueError("emission factors must not be negative")
    typical = _VEHICLES if vehicles is None else vehicles
    count = pd.Series(np.nan, index=range(len(roads)))
    heavy_share = pd.Series(_OTHER_HEAVY, index=count.index)
    if class_column in roads.columns:
        kind = roads[class_column].astype(str).reset_index(drop=True)
        main = kind.str.removesuffix("_link")
        by_main = main.map(typical).astype(float) * np.where(kind == main, 1.0, _LINK_SHARE)
        count = kind.map(typical).astype(float).fillna(by_main)
        heavy_share = main.map(_HEAVY).astype(float).fillna(_OTHER_HEAVY)
    if vehicles_column is not None:
        known = pd.to_numeric(roads[vehicles_column], errors="coerce").reset_index(drop=True)
        count = known.fillna(count)
    count = count.fillna(0).clip(lower=0)
    heavy = count * heavy_share
    if heavy_column is not None:
        heavy = pd.to_numeric(roads[heavy_column], errors="coerce").reset_index(drop=True).fillna(heavy)
    heavy = np.clip(heavy, 0, count)
    emission = ((count - heavy) * light_factor + heavy * heavy_factor) / 1000
    if "tunnel" in roads.columns:
        hidden = roads["tunnel"].astype(str).str.lower().isin(_TUNNELS).to_numpy()
        emission = emission.where(~hidden, 0.0)
    result = roads
    result["vehicles"] = count.to_numpy()
    result["emission"] = emission.to_numpy()
    return result
