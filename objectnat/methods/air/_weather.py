"""Hourly turbulence over a city from ordinary weather data (Holtslag and van Ulden, 1983)."""

from typing import NamedTuple

import numpy as np
import pandas as pd

WEATHER_COLUMNS = {
    "wind_speed": "wind speed at 10 m over open country (m/s)",
    "wind_direction": "direction the wind blows from (degrees clockwise from north)",
    "temperature": "air temperature (°C)",
    "radiation": "solar radiation (W/m²)",
    "cloud_cover": "cloud cover (%)",
    "mixing_height": "mixing height (m)",
}
KARMAN, GRAVITY = 0.4, 9.81
HEAT_CAPACITY = 1.2 * 1005  # of a cubic metre of air, J/(m³ K)
BLENDING_HEIGHT = 60.0  # m: the wind up there no longer depends on what lies below
OPEN_ROUGHNESS = 0.03  # m: wind of weather stations and reanalyses is given for open country
CITY_COOLING = 0.1  # night cooling of the air over a city relative to open country; from hourly NOx in Berlin
MOISTURE = 0.6  # share of the available heat that a partly green city spends on evaporation (Priestley-Taylor)
MIN_MIXING_HEIGHT = 100.0
NEUTRAL = 1e5


class Turbulence(NamedTuple):
    """Hourly friction velocity (m/s), Obukhov length (m), mixing height (m) and convective velocity (m/s)."""

    friction: np.ndarray
    obukhov: np.ndarray
    mixing: np.ndarray
    convective: np.ndarray


def check_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Hourly weather as floats with a UTC index."""
    if not isinstance(weather, pd.DataFrame):
        raise TypeError("weather must be a DataFrame")
    missing = [name for name in WEATHER_COLUMNS if name not in weather.columns]
    if missing:
        descriptions = ", ".join(f"{name} ({meaning})" for name, meaning in WEATHER_COLUMNS.items())
        raise ValueError(f"weather is missing {', '.join(missing)}. Expected columns: {descriptions}")
    if not isinstance(weather.index, pd.DatetimeIndex):
        raise ValueError("weather must have a DatetimeIndex")
    if weather.empty:
        raise ValueError("weather is empty")
    try:
        table = weather[list(WEATHER_COLUMNS)].astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("weather columns must contain numeric values") from exc
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("weather has missing values; fill them or drop these hours")
    index = table.index
    return table.set_axis(index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC"))


def _psi(z, obukhov):
    s = z / obukhov
    x = (1 + 16 * np.maximum(-s, 0)) ** 0.25
    unstable = 2 * np.log((1 + x) / 2) + np.log((1 + x * x) / 2) - 2 * np.arctan(x) + np.pi / 2
    return np.where(s > 0, -5 * np.minimum(s, 1) - 5 * np.log(np.maximum(s, 1)), unstable)


def _profile(z, roughness, obukhov):
    return np.log(z / roughness) - _psi(z, obukhov) + _psi(roughness, obukhov)


def _similarity(wind, z, roughness, heat, cooling, kelvin):
    """Friction velocity and Obukhov length from the wind at ``z``; ``cooling`` is the temperature scale at night."""
    friction = KARMAN * wind / np.log(z / roughness)
    obukhov = np.full_like(wind, NEUTRAL)
    for _ in range(40):
        scale = np.where(heat > 0, -heat / (HEAT_CAPACITY * friction), cooling)
        scale = np.where(np.abs(scale) < 1e-6, 1e-6, scale)
        obukhov = friction**2 * kelvin / (KARMAN * GRAVITY * scale)
        obukhov = np.where(obukhov > 0, np.maximum(obukhov, 5), np.minimum(obukhov, -5))
        updated = KARMAN * wind / np.maximum(_profile(z, roughness, obukhov), 1)
        friction = (friction + np.maximum(updated, 0.03)) / 2
    return friction, obukhov


def city_turbulence(weather: pd.DataFrame, roughness: float) -> Turbulence:
    """Turbulence over the city for the wind measured at 10 m over open country."""
    wind = np.maximum(weather.wind_speed.to_numpy(), 0.5)
    clouds = np.clip(weather.cloud_cover.to_numpy() / 100, 0, 1)
    celsius = weather.temperature.to_numpy()
    kelvin = celsius + 273.15
    net = (0.82 * weather.radiation.to_numpy() + 5.31e-13 * kelvin**6 - 5.67e-8 * kelvin**4 + 60 * clouds) / 1.12
    slope = 4098 * 0.6108 * np.exp(17.27 * celsius / (celsius + 237.3)) / (celsius + 237.3) ** 2
    ratio = 0.066 / slope
    heat = (1 - MOISTURE + ratio) / (1 + ratio) * 0.9 * net - 20
    cooling = 0.09 * (1 - 0.5 * clouds**2)

    friction, obukhov = _similarity(wind, 10.0, OPEN_ROUGHNESS, heat, cooling, kelvin)
    aloft = friction / KARMAN * _profile(BLENDING_HEIGHT, OPEN_ROUGHNESS, obukhov)
    friction, obukhov = _similarity(
        np.maximum(aloft, 0.5), BLENDING_HEIGHT, roughness, heat, CITY_COOLING * cooling, kelvin
    )
    obukhov = np.where(obukhov > 0, np.maximum(obukhov, 10), np.minimum(obukhov, -10))
    mixing = np.maximum(weather.mixing_height.to_numpy(), MIN_MIXING_HEIGHT)
    convective = np.where(obukhov < 0, friction * np.cbrt(np.maximum(-mixing / (KARMAN * obukhov), 0)), 0.0)
    return Turbulence(friction, obukhov, mixing, convective)
