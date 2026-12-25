"""Mean concentration around a source for a whole series of weather, as tables by direction and distance."""

from typing import NamedTuple

import numpy as np

from objectnat._rust import air_plumes  # pylint: disable=no-name-in-module

from ._weather import Turbulence

INVERSE_OBUKHOV = np.array([-0.1, -0.06, -0.035, -0.02, -0.01, -0.004, 0, 0.004, 0.01, 0.02, 0.05, 0.1])
MIXING_HEIGHTS = np.array([100, 150, 220, 330, 500, 750, 1100, 1700, 2500.0])
DIRECTIONS = 72
SMALL = 1e-5  # stands for zero in the inverse Obukhov length
LOCAL_DISTANCE = 300.0  # m: dilution of the hours is compared at this distance


class Plume(NamedTuple):
    """Tables by direction to the source and distance: concentration times distance, the same times travel time."""

    distance: np.ndarray
    concentration: np.ndarray
    age: np.ndarray
    dilution: np.ndarray  # concentration of each hour for a constant source, s/m²


def mean_plume(
    turbulence: Turbulence,
    direction: np.ndarray,
    rate: np.ndarray,
    *,
    source: tuple[float, float],
    receiver: float,
    roughness: float,
    nearest: float,
    radius: float,
    max_workers: int | None = None,
) -> Plume:
    """
    Average the plumes of all hours. ``direction`` is where the wind blows from (degrees), ``rate`` the relative
    emission of each hour. The vertical spread is solved once per class of stability and mixing height; the friction
    velocity only scales it.
    """
    friction, obukhov, mixing, convective = turbulence
    near = np.abs(1 / obukhov[:, None] - INVERSE_OBUKHOV).argmin(axis=1)
    high = np.abs(np.log(mixing[:, None] / MIXING_HEIGHTS)).argmin(axis=1)
    codes, hour_class = np.unique(near * len(MIXING_HEIGHTS) + high, return_inverse=True)
    lengths = 1 / np.where(INVERSE_OBUKHOV == 0, SMALL, INVERSE_OBUKHOV)
    classes = [(lengths[c // len(MIXING_HEIGHTS)], MIXING_HEIGHTS[c % len(MIXING_HEIGHTS)]) for c in codes]
    distance = np.r_[np.geomspace(nearest, radius, 70), radius * 1.5]
    spread, speed = air_plumes(classes, roughness, source, receiver, distance.tolist(), n_threads=max_workers)

    # directions of the plume vary within the hour: gusts, convection and slow meandering of a weak wind
    sideways = np.sqrt((1.9 * friction) ** 2 + 0.35 * convective**2 + 0.25)
    moving = friction * speed[hour_class, np.searchsorted(distance, 200.0).clip(max=len(distance) - 1)]
    angle = np.clip(sideways / moving, 0.1, 3.0)
    towards = (np.arange(DIRECTIONS) + 0.5) * 2 * np.pi / DIRECTIONS
    weight = np.zeros((2, len(codes), DIRECTIONS))
    for start in range(0, len(friction), 20_000):
        part = slice(start, start + 20_000)
        turn = (towards - np.radians(direction[part])[:, None] + np.pi) % (2 * np.pi) - np.pi
        share = sum(np.exp(-0.5 * ((turn + 2 * np.pi * k) / angle[part, None]) ** 2) for k in (-1, 0, 1))
        share *= (rate[part] / friction[part])[:, None] / (share.sum(axis=1, keepdims=True) * 2 * np.pi / DIRECTIONS)
        np.add.at(weight[0], hour_class[part], share)
        np.add.at(weight[1], hour_class[part], share / friction[part, None])
    weight /= len(friction)
    local = np.array([np.interp(LOCAL_DISTANCE, distance, row) for row in spread])
    return Plume(
        distance,
        np.ascontiguousarray(weight[0].T @ spread),
        np.ascontiguousarray(weight[1].T @ (spread * distance / speed)),
        local[hour_class] / friction,
    )
