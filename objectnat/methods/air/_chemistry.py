"""Share of NO2 in nitrogen oxides: NO + O3 -> NO2 in the time the air has had, and sunlight that reverses it."""

import numpy as np
import pandas as pd

NO2_PPB, NO_PPB, O3_PPB = 1.88, 1.23, 1.96  # µg/m³ in one ppb
AGES = np.geomspace(20, 7200, 16)


def nitrogen_dioxide(
    local: np.ndarray,
    age: np.ndarray,
    *,
    background: float,
    ozone: np.ndarray,
    primary: float,
    weather: pd.DataFrame,
    dilution: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean NO2 and NO (µg/m³) for local NOx (µg/m³ as NO2) of the given age in seconds.

    Every hour has its own dilution, ozone and sunlight: the reaction runs out of ozone in calm hours, which mean
    values cannot show. The mixture reacts for its age (Düring et al., 2011).
    """
    kelvin = weather.temperature.to_numpy() + 273.15
    sun = weather.radiation.to_numpy()
    photolysis = np.maximum(1.47e-5 * sun - 4.84e-9 * sun**2, 0)  # 1/s, Trebs et al. (2009)
    per_ppb = 1e-9 * 101325 / (1.380649e-23 * kelvin) * 1e-6  # molecules in a cm³
    rate = 3.0e-12 * np.exp(-1500 / kelvin) * per_ppb  # 1/(ppb s)
    base = background / NO2_PPB
    top = max(float(np.nanmax(local, initial=0)), 1.0)
    levels = top * np.linspace(0, 1, 60) ** 2
    table = np.empty((len(AGES), len(levels)))
    for j, level in enumerate(levels):
        emitted = level / NO2_PPB * dilution
        ready = base + primary * emitted
        total, oxidant = base + emitted, ozone / O3_PPB + ready
        for i, seconds in enumerate(AGES):
            b = total + oxidant + (photolysis + 1 / seconds) / rate
            c = total * oxidant + ready / (rate * seconds)
            table[i, j] = ((b - np.sqrt(np.maximum(b * b - 4 * c, 0))) / 2).mean()
    row = np.interp(np.log(np.clip(age, AGES[0], AGES[-1])), np.log(AGES), np.arange(len(AGES)))
    column = np.interp(local, levels, np.arange(len(levels)))
    i = np.minimum(np.nan_to_num(row).astype(int), len(AGES) - 2)
    j = np.minimum(np.nan_to_num(column).astype(int), len(levels) - 2)
    f, g = row - i, column - j
    no2 = (1 - f) * ((1 - g) * table[i, j] + g * table[i, j + 1]) + f * (
        (1 - g) * table[i + 1, j] + g * table[i + 1, j + 1]
    )
    return no2 * NO2_PPB, np.maximum(local / NO2_PPB + base - no2, 0) * NO_PPB
