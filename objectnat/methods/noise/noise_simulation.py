"""The former wave-front function, kept as a deprecated name of the receiver-grid model."""

import warnings

import geopandas as gpd

from objectnat.methods.noise.noise_grid import simulate_noise_grid

# parameters of the wave-front algorithm that have no meaning on a receiver grid
_WITHOUT_EFFECT = ("tree_resolution", "dead_area_r", "use_parallel")


def simulate_noise(
    source_points: gpd.GeoDataFrame,
    obstacles: gpd.GeoDataFrame | None,
    source_noise_db: float | None = None,
    geometric_mean_freq_hz: float | None = None,
    **kwargs,
) -> gpd.GeoDataFrame:
    """
    Deprecated name of :func:`simulate_noise_grid`; it will be removed in ObjectNat 4.0.

    The wave-front model behind this function took the loudest reflection instead of the sum of the sound energies and
    spread every reflection in all directions, which made noise reach too far. Calls are passed on to
    :func:`simulate_noise_grid`, so the levels differ from those of ObjectNat 3.5 and older.

    Args:
        source_points, obstacles, source_noise_db, geometric_mean_freq_hz:
            As in :func:`simulate_noise_grid`.

    Keyword Args:
        standart_absorb_ratio (float, optional): Former spelling of ``standard_absorb_ratio``.
        tree_resolution, dead_area_r, use_parallel: Accepted without any effect.
        **kwargs: Any other argument of :func:`simulate_noise_grid`.

    Returns:
        gpd.GeoDataFrame:
            The result of :func:`simulate_noise_grid`.
    """
    warnings.warn(
        "simulate_noise is deprecated and will be removed in ObjectNat 4.0: it now returns the result of "
        "simulate_noise_grid, call that function instead.",
        FutureWarning,
        stacklevel=2,
    )
    for name in _WITHOUT_EFFECT:
        kwargs.pop(name, None)
    if "standart_absorb_ratio" in kwargs:
        kwargs["standard_absorb_ratio"] = kwargs.pop("standart_absorb_ratio")
    return simulate_noise_grid(source_points, obstacles, source_noise_db, geometric_mean_freq_hz, **kwargs)
