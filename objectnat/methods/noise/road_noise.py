"""Estimate noise levels of roads and tram lines from their classes."""

import geopandas as gpd
import numpy as np
import pandas as pd

from objectnat import config
from objectnat.methods.air.emissions import _VEHICLES
from objectnat.methods.utils.inputs import read_layer

# Approximate traffic levels at 1 m from a line, originally used for the noise load of the ecology environment field.
ROAD_NOISE_DB = {
    "motorway": 77,
    "trunk": 75,
    "primary": 75,
    "secondary": 70,
    "tertiary": 65,
    "residential": 55,
    "unclassified": 55,
    "living_street": 52,
    "service": 52,
    "tram": 70,
}


def get_road_noise(
    roads: gpd.GeoDataFrame,
    *,
    class_column: str = "highway",
    levels: dict[str, float] | None = None,
    vehicles_column: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Estimate the line-source levels of roads and tram lines for :func:`simulate_noise_grid`.

    The defaults describe typical traffic by OpenStreetMap class. Where a count and a typical count for that class
    are available, the level changes by ``10 lg(count / typical)`` dB. Ramp classes ending in ``_link``
    use their parent class.

    Args:
        roads: Road or tram lines. Rows with a ``tunnel`` tag other than an empty value or ``"no"`` are left out.
        class_column: Column with the road class. Use a column containing ``"tram"`` for tram lines.
        levels: Levels in dB at 1 m, by class. These override or add to the defaults.
        vehicles_column: Column with vehicles per day. Counts used for the adjustment must be positive.
            Roads without a count or without typical traffic for their class use the class level.

    Returns:
        Roads with known levels in their original CRS, with ``source_noise_db`` in dB at 1 m
        and ``geometric_mean_freq_hz`` set to 1000 Hz.
    """
    roads = read_layer(roads, "roads", kinds=("LineString",))
    for parameter, column in (("class_column", class_column), ("vehicles_column", vehicles_column)):
        if column is not None and column not in roads:
            raise ValueError(f"roads have no {parameter} {column!r}")
    if "tunnel" in roads:
        surface = roads["tunnel"].astype("string").fillna("").str.strip().str.lower().isin(("", "no"))
        roads = roads[surface]

    by_class = ROAD_NOISE_DB if levels is None else {**ROAD_NOISE_DB, **levels}
    kinds = roads[class_column].astype("string").str.removesuffix("_link")
    level = pd.to_numeric(kinds.map(by_class), errors="coerce").to_numpy(dtype=float)
    invalid_levels = kinds.isin(by_class) & ~np.isfinite(level)
    if invalid_levels.any():
        raise ValueError("levels must contain finite numbers")
    known = np.isfinite(level)
    if not known.all():
        config.logger.warning(f"roads: {int((~known).sum())} rows without a known noise level are left out")

    if vehicles_column is not None:
        counts = roads[vehicles_column]
        values = pd.to_numeric(counts, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        typical = kinds.map(_VEHICLES).to_numpy(dtype=float)
        use = known & np.isfinite(typical) & counts.notna().to_numpy()
        if not (np.isfinite(values[use]) & (values[use] > 0)).all():
            raise ValueError(f"vehicles_column {vehicles_column!r} in roads must contain positive numbers")
        level[use] += 10 * np.log10(values[use] / typical[use])
    return roads.iloc[known].assign(source_noise_db=level[known], geometric_mean_freq_hz=1000)
