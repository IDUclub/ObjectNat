"""Unit tests for the pure geometry helpers in ``utils/geom_utils``.

All in-memory shapely — no network graph or data fixtures.
"""

import pytest
from shapely import MultiPolygon, Point, Polygon, box

from objectnat.methods.utils.geom_utils import polygons_to_multilinestring


# --------------------------------------------------------------------------- #
# polygons_to_multilinestring
# --------------------------------------------------------------------------- #
def test_polygons_to_multilinestring_simple_polygon():
    result = polygons_to_multilinestring(box(0, 0, 1, 1))
    assert result.geom_type == "MultiLineString"
    assert len(result.geoms) == 1


def test_polygons_to_multilinestring_polygon_with_hole():
    poly = Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        holes=[[(2, 2), (2, 4), (4, 4), (4, 2)]],
    )
    result = polygons_to_multilinestring(poly)
    # exterior ring + one interior ring
    assert len(result.geoms) == 2


def test_polygons_to_multilinestring_multipolygon():
    multi = MultiPolygon([box(0, 0, 1, 1), box(2, 2, 3, 3)])
    result = polygons_to_multilinestring(multi)
    assert len(result.geoms) == 2


def test_polygons_to_multilinestring_rejects_non_polygon():
    with pytest.raises(TypeError):
        polygons_to_multilinestring(Point(0, 0))
