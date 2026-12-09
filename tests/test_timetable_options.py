import geopandas as gpd
import numpy as np
import pytest

from objectnat.methods.accessibility._utils import timetable_kwargs
from objectnat.methods.accessibility.opportunities import _minutes, _open_mask
from objectnat.methods.accessibility.profile import _clock


def test_timetable_kwargs_keeps_only_set_options():
    assert not timetable_kwargs()
    assert timetable_kwargs(departure_time="08:00", stat=85, max_transfers=0) == {
        "departure_time": "08:00",
        "stat": 85,
        "max_transfers": 0,
    }


@pytest.mark.parametrize("value, minutes", [("08:30", 510), ("25:15", 1515), (" 7:05 ", 425), (90, 90.0)])
def test_minutes(value, minutes):
    assert _minutes(value) == minutes


@pytest.mark.parametrize("minutes, clock", [(0, "00:00"), (510, "08:30"), (1515, "25:15"), (59.6, "01:00")])
def test_clock(minutes, clock):
    assert _clock(minutes) == clock


def _services():
    return gpd.GeoDataFrame(
        {"opens": ["08:00", "08:00", "22:00", None], "closes": ["15:00", 21 * 60, "02:00", None]},
        geometry=gpd.points_from_xy([0, 1, 2, 3], [0, 0, 0, 0]),
    ).fillna({"opens": "00:00", "closes": "24:00"})


@pytest.mark.parametrize(
    "arrival, expected",
    [
        ("10:00", [True, True, False, True]),
        ("16:00", [False, True, False, True]),
        ("23:00", [False, False, True, True]),
        ("01:00", [False, False, True, True]),  # after midnight: still yesterday's evening opening
        ("07:00", [False, False, False, True]),
        (("14:30", "15:30"), [False, True, False, True]),  # must stay open for the whole window
    ],
)
def test_open_mask(arrival, expected):
    mask = _open_mask(_services(), "opens", "closes", arrival)
    assert mask.tolist() == expected


def test_open_mask_without_columns_keeps_everything():
    assert _open_mask(_services(), None, None, None).all()


def test_open_mask_one_column():
    only_closing = _open_mask(_services(), None, "closes", "16:00")
    assert only_closing.tolist() == [False, True, False, True]
    assert np.array_equal(_open_mask(_services(), "opens", None, "07:00"), [False, False, False, True])


def test_open_mask_needs_arrival_time():
    with pytest.raises(ValueError, match="arrival_time"):
        _open_mask(_services(), "opens", "closes", None)
