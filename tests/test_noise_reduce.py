"""Air absorption table: exact values and interpolation, checked by hand against ``noise_init_data``."""

import pytest

from objectnat.methods.noise.noise_reduce import _absorption_rates


@pytest.mark.parametrize(
    ("temperature", "frequency", "expected"),
    [
        (20, 2000, 0.0096),  # in the table
        (0, 8000, 0.156),
        (15, 500, 0.0024),  # between 10 and 20 degrees
        (20, 750, 0.004),  # between 500 and 1000 Hz
        (15, 750, 0.003475),  # both
    ],
)
def test_air_absorption(temperature, frequency, expected):
    air, _ = _absorption_rates(temperature, [frequency])
    assert air[0] == pytest.approx(expected)


def test_values_outside_the_table_take_the_nearest():
    assert _absorption_rates(60, [2000])[0] == pytest.approx(_absorption_rates(30, [2000])[0])
    assert _absorption_rates(20, [20])[0] == pytest.approx(_absorption_rates(20, [63])[0])
