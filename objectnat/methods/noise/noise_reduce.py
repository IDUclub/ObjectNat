from numbers import Real

import numpy as np
import pandas as pd

from objectnat import config

from .noise_init_data import air_resist_ratio

logger = config.logger

MAX_DB_VALUE = 194  # the loudest undistorted sound in air at sea level, dB

_TABLE = air_resist_ratio.sort_index().sort_index(axis=1)
_FREQS = _TABLE.index.to_numpy(dtype=float)
_TEMPS = _TABLE.columns.to_numpy(dtype=float)
_VALUES = _TABLE.to_numpy(dtype=float)


def _warn_air_temperature(temp):
    if temp > _TEMPS[-1] or temp < _TEMPS[0]:
        logger.warning(
            f"The specified temperature of {temp}°C is outside the tabulated data range. "
            f"The air resistance coefficient for these values may be inaccurate. "
            f"Recommended temperature range: {min(air_resist_ratio.columns)}°C "
            f"to {max(air_resist_ratio.columns)}°C."
        )


def _warn_air_frequency(freq):
    if freq > _FREQS[-1] or freq < _FREQS[0]:
        logger.warning(
            f"The specified geometric mean frequency of {freq} Hz is outside the tabulated data range."
            f" The air resistance coefficient for these values may be inaccurate."
            f" Recommended frequency range: {min(air_resist_ratio.index)} Hz to {max(air_resist_ratio.index)} Hz."
        )


def _absorption_rates(temp, frequencies):
    unique, inverse = np.unique(frequencies, return_inverse=True)
    _warn_air_temperature(temp)
    for freq in unique[(unique < _FREQS[0]) | (unique > _FREQS[-1])]:
        _warn_air_frequency(freq)

    temp = np.clip(temp, _TEMPS[0], _TEMPS[-1])
    upper = min(np.searchsorted(_TEMPS, temp), len(_TEMPS) - 1)
    air = np.interp(unique, _FREQS, _VALUES[:, upper])
    if temp != _TEMPS[upper]:
        lower = upper - 1
        below = np.interp(unique, _FREQS, _VALUES[:, lower])
        air = (air - below) / (_TEMPS[upper] - _TEMPS[lower]) * (temp - _TEMPS[lower]) + below
    return air[inverse], vegetation_db_per_m(unique)[inverse]


def _reaches(levels, targets, air, is_point):
    active = levels > targets
    reach = np.zeros(len(levels))
    if not active.any():
        return reach
    levels, targets, air, is_point = np.broadcast_arrays(levels, targets, air, is_point)
    unique, inverse = np.unique(
        np.column_stack([levels[active], targets[active], air[active], is_point[active]]),
        axis=0,
        return_inverse=True,
    )
    level, target, rate, point = unique.T
    spread = np.where(point, 20.0, 10.0)
    lo, hi = np.full(len(unique), -9.0), np.full(len(unique), 7.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        louder = level - spread * mid - rate * np.float_power(10.0, mid) > target
        lo = np.where(louder, mid, lo)
        hi = np.where(louder, hi, mid)
    reach[active] = np.float_power(10.0, lo)[inverse.ravel()]
    return reach


def source_values(sources, column: str, default: float | None) -> np.ndarray:
    """
    Per-source ``source_noise_db`` or ``geometric_mean_freq_hz``: the column of ``sources`` when it exists,
    otherwise ``default`` for every source. Levels above the physical limit in air are rejected.
    """
    if column in sources.columns:
        values = pd.to_numeric(sources[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    elif default is None:
        raise ValueError(f"Either {column!r} must be provided or sources must have that column.")
    else:
        if not isinstance(default, Real):
            raise TypeError(f"{column} must be a number")
        values = np.full(len(sources), float(default))
    if not np.isfinite(values).all():
        raise ValueError(f"{column} of sources must be numbers without gaps")
    if column == "geometric_mean_freq_hz" and (values <= 0).any():
        raise ValueError(f"{column} must be positive")
    if column == "source_noise_db" and (values > MAX_DB_VALUE).any():
        raise ValueError(f"source_noise_db exceeds the physical limit of {MAX_DB_VALUE} dB in air.")
    return values


def vegetation_db_per_m(geometric_mean_freq_hz: float) -> float:
    """Attenuation by foliage in dB per metre of vegetation crossed, growing with the cube root of the frequency."""
    return 0.08 * geometric_mean_freq_hz ** (1 / 3) / 8
