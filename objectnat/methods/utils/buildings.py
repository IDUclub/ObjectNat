"""Heights and storeys of buildings, read the same way by every method."""

import re

import geopandas as gpd
import numpy as np
import pandas as pd

from objectnat import config
from objectnat.methods.utils.inputs import check_positive

logger = config.logger

HEIGHT, STOREYS = "height", "building:levels"
STOREY_HEIGHT = 3.0  # m
DEFAULT_STOREYS = 3
DEFAULT_HEIGHT = DEFAULT_STOREYS * STOREY_HEIGHT
NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)")


def osm_numbers(values):
    """First number of every value of a column: OSM text may have units, decimal commas and semicolon lists."""
    values = pd.Series(values, copy=False).reset_index(drop=True)
    result = np.full(len(values), np.nan)
    present = values.notna().to_numpy()
    if pd.api.types.is_float_dtype(values.dtype) or pd.api.types.is_integer_dtype(values.dtype):
        result = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    elif present.any():
        text = values[present].astype(str).str.extract(NUMBER, expand=False).str.replace(",", ".", regex=False)
        result[present] = text.astype(float).to_numpy()
    result[~np.isfinite(result)] = np.nan
    return result


def get_building_heights(
    buildings: gpd.GeoDataFrame,
    *,
    height_column: str | None = "height",
    storeys_column: str | None = "building:levels",
    storey_height: float = STOREY_HEIGHT,
    default_height: float | None = None,
) -> gpd.GeoDataFrame:
    """
    Bring the heights of buildings to the form that all methods read: ``height`` in metres and ``building:levels``.

    Methods with building heights (sunlight, viewsheds, noise, air) take ``height`` of a building, else three metres
    for each of its ``building:levels``, else their ``default_height``. Tables with these two columns, such as buildings
    from OpenStreetMap, need no preparation. Use this function when the columns are called differently, storeys are
    higher or lower, or you want to see which buildings have no height.

    Numbers may be text with a unit or a decimal comma, such as ``"15 m"`` or ``"9,5"``. Zero and negative
    numbers mean "unknown".

    Args:
        buildings (gpd.GeoDataFrame):
            Buildings; other columns stay as they are.
        height_column (str | None, optional):
            Column with the height in metres; ``None`` if there is none to trust.
        storeys_column (str | None, optional):
            Column with the number of storeys, used where the height is unknown.
        storey_height (float, optional):
            Height of one storey in metres.
        default_height (float | None, optional):
            Height of buildings with neither, in metres. ``None`` leaves them empty: the methods then use their own
            ``default_height`` and tell for how many buildings.

    Returns:
        gpd.GeoDataFrame: A copy with the numeric columns ``height`` and ``building:levels`` and ``height_source``:
            ``"height"``, ``"storeys"``, ``"default"`` or ``None``.

    Raises:
        ValueError: If a named column does not exist or a height is not positive.

    Examples:
        >>> buildings = get_building_heights(buildings, storeys_column="storeys_count")
        >>> buildings["height_source"].value_counts(dropna=False)
        >>> sun = get_insolation(buildings, "2026-03-21")
    """
    check_positive(storey_height=storey_height)
    if default_height is not None:
        check_positive(default_height=default_height)
    for column, usual in ((height_column, HEIGHT), (storeys_column, STOREYS)):
        if column is not None and column != usual and column not in buildings.columns:
            raise ValueError(f"buildings have no column {column!r}")
    height, storeys = _positive(buildings, height_column), _positive(buildings, storeys_column)
    source = np.where(np.isfinite(height), "height", np.where(np.isfinite(storeys), "storeys", None))
    height = np.where(np.isfinite(height), height, storeys * storey_height)
    if default_height is not None:
        source[np.isnan(height)] = "default"
        height = np.where(np.isnan(height), float(default_height), height)
    return buildings.assign(**{HEIGHT: height, STOREYS: storeys, "height_source": source})


def _positive(buildings, column) -> np.ndarray:
    if column is None or column not in buildings.columns:
        return np.full(len(buildings), np.nan)
    values = osm_numbers(buildings[column])
    return np.where(values > 0, values, np.nan)


def building_heights(
    buildings, default_height: float | None, *, storey_height: float = STOREY_HEIGHT, name: str = "buildings"
) -> np.ndarray:
    """Heights in metres: ``height``, else storeys, else ``default_height`` (NaN for ``None``), with a warning."""
    if default_height is not None and not default_height > 0:
        raise ValueError("default_height must be > 0 or None")
    height = _positive(buildings, HEIGHT)
    height = np.where(np.isfinite(height), height, _positive(buildings, STOREYS) * storey_height)
    missing = np.isnan(height)
    if missing.any() and default_height is not None:
        logger.warning(
            f"{int(missing.sum())} of {len(height)} {name} have neither 'height' nor 'building:levels': "
            f"{default_height:g} m is taken; get_building_heights reads other columns"
        )
        height[missing] = float(default_height)
    return height


def building_storeys(buildings, default: float | None = DEFAULT_STOREYS) -> np.ndarray:
    """Storeys: ``building:levels``, else the height in storeys of three metres, else ``default`` (NaN for ``None``)."""
    storeys = _positive(buildings, STOREYS)
    from_height = np.maximum(np.round(_positive(buildings, HEIGHT) / STOREY_HEIGHT), 1)
    storeys = np.where(np.isfinite(storeys), storeys, from_height)
    return storeys if default is None else np.where(np.isfinite(storeys), storeys, float(default))
