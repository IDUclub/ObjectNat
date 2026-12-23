"""Reflections of the receiver-grid noise model: against a plain reference, and the ways that are easily lost."""

from itertools import permutations

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, box

from objectnat import simulate_noise_grid
from objectnat.methods.noise.noise_reduce import get_air_resist_ratio

CRS = 32636
X0, Y0 = 350_000.0, 6_650_000.0
WAVELENGTH = (331.3 + 0.606 * 20) / 1000
OPTIONS = {
    "source_noise_db": 100.0,
    "geometric_mean_freq_hz": 1000.0,
    "target_noise_db": 45,
    "grid_step": 4,
    "output": "receivers",
    "diffraction": False,
    "source_height": 1.5,
    "receiver_height": 1.5,
}


def frame(geometries, **columns):
    moved = [shapely.transform(g, lambda xy: xy + [X0, Y0]) for g in geometries]
    return gpd.GeoDataFrame(columns, geometry=moved, crs=CRS)


def levels(sources, houses, **options):
    result = simulate_noise_grid(sources, houses, **{**OPTIONS, **options})
    x, y = result.geometry.x - X0, result.geometry.y - Y0
    return {(round(a), round(b)): level for a, b, level in zip(x, y, result.noise_level)}


def houses_of(*boxes, height=9.0):
    return frame([box(*b) for b in boxes], height=np.full(len(boxes), height, dtype=float))


SCENE = houses_of((20, -30, 32, 25), (-45, -20, -30, 30), (55, -20, 68, 30), (-10, 45, 40, 58), (30, -62, 60, -50))


# ------------------------------------------------------------------ a reference without any shortcuts
def reference(houses, source, receiver, count, far, over_roofs):
    """Level at the receiver over all chains of up to ``count`` walls."""
    walls = []
    for house, height in zip(houses.geometry, houses.height):
        ring = shapely.get_coordinates(shapely.orient_polygons(house)) - [X0, Y0]
        walls += [(ring[k], ring[k + 1], height) for k in range(len(ring) - 1)]
    source, receiver = np.array(source, float), np.array(receiver, float)

    def cross(p, q):
        return p[0] * q[1] - p[1] * q[0]

    def in_front(p, wall):
        return cross(wall[1] - wall[0], p - wall[0]) < -1e-9

    def gap(p, wall):
        return LineString(wall[:2]).distance(Point(p))

    def mirrored(p, wall):
        along = (wall[1] - wall[0]) / np.linalg.norm(wall[1] - wall[0])
        foot = wall[0] + along * np.dot(p - wall[0], along)
        return 2 * foot - p

    def meets(p, q, wall):
        d, e = q - p, wall[1] - wall[0]
        den = cross(d, e)
        if abs(den) < 1e-12:
            return None
        t, u = cross(wall[0] - p, e) / den, cross(wall[0] - p, d) / den
        return t if 1e-9 < t < 1 - 1e-9 and 0 <= u <= 1 else None

    def energy(chain):
        images = [source]
        for k in chain:
            if not in_front(images[-1], walls[k]):
                return 0.0
            images.append(mirrored(images[-1], walls[k]))
        way = [receiver]
        for k, image in zip(reversed(chain), reversed(images)):
            t = meets(image, way[-1], walls[k])
            if t is None or not in_front(way[-1], walls[k]):
                return 0.0
            way.append(image + t * (way[-1] - image))
        way.append(source)
        length = sum(np.linalg.norm(q - p) for p, q in zip(way, way[1:]))
        tops, mirrors, gone = [], [], 0.0
        ends = [None, *reversed(chain), None]
        for k, (p, q) in enumerate(zip(way, way[1:])):
            leg = np.linalg.norm(q - p)
            for j, wall in enumerate(walls):
                if j not in ends[k : k + 2] and (t := meets(p, q, wall)) is not None:
                    tops.append((gone + t * leg, wall[2] - 1.5))
            gone += leg
            if ends[k + 1] is not None:
                mirrors.append((gone, walls[ends[k + 1]][2] - 1.5))
        result = 0.95 ** len(chain) / max(length, 1) ** 2 * 10 ** (-get_air_resist_ratio(20, 1000, True) * length / 10)
        if not tops:
            return result
        if not over_roofs:
            return 0.0
        hull = shapely.convex_hull(shapely.multipoints([(0, 0), (length, 0), *tops]))
        upper = sorted({tuple(p) for p in shapely.get_coordinates(hull)})
        height = np.interp([x for x, _ in mirrors], *zip(*upper)) if mirrors else np.empty(0)
        if any(h >= top - 0.1 for h, (_, top) in zip(height, mirrors)):
            return 0.0
        path = shapely.length(shapely.linestrings(upper))
        apart = upper[-2][0] - upper[1][0]
        ratio = (5 * WAVELENGTH / apart) ** 2 if apart > 0 else np.inf
        shape = (1 + ratio) / (1 / 3 + ratio) if apart > 0 else 1.0
        return result * max(1 / (3 + 40 * shape * (path - length) / WAVELENGTH), 10**-2.5 if apart > 0 else 0.01)

    near = [k for k, wall in enumerate(walls) if min(gap(source, wall), gap(receiver, wall)) <= far]
    chains = [()] + [c for n in range(1, count + 1) for c in permutations(near, n)]
    return 100 + 10 * np.log10(max(sum(energy(c) for c in chains), 1e-30))


@pytest.mark.parametrize("over_roofs", [False, True])
@pytest.mark.parametrize("count", [1, 2])
def test_matches_a_plain_reference(count, over_roofs):
    options = {"height_column": "height"} if over_roofs else {}
    source = (3, 4)
    got = levels(frame([Point(source)]), SCENE, reflection_n=count, reflection_max_dist=40, **options)
    places = np.random.default_rng(5).choice(len(got), 25, replace=False)
    for place in np.array(list(got))[places]:
        assert got[tuple(place)] == pytest.approx(reference(SCENE, source, place, count, 40, over_roofs), abs=0.15)


# ------------------------------------------------------------------ ways that were lost up to 3.4.0
def test_a_yard_reflects_what_comes_over_the_roof():
    # the wall opposite faces the source, but the house in between hides it
    houses = houses_of((20, -80, 30, 80), (60, -80, 70, 80))
    sources = frame([Point(0, 0)])
    options = {"height_column": "height", "target_noise_db": 20}
    without = levels(sources, houses, reflection_n=0, **options)
    one = levels(sources, houses, reflection_n=1, **options)
    two = levels(sources, houses, reflection_n=2, **options)
    assert one[(52, 0)] > without[(52, 0)] + 1.5
    assert two[(52, 0)] > one[(52, 0)] + 0.3


def test_a_wall_near_the_listener_reflects_a_far_source():
    houses = houses_of((200, -40, 210, 40))
    options = {"reflection_max_dist": 30, "target_noise_db": 30}
    got = levels(frame([Point(0, 0)]), houses, reflection_n=1, **options)
    without = levels(frame([Point(0, 0)]), houses, reflection_n=0, **options)
    assert got[(192, 0)] > without[(192, 0)] + 2  # 8 m in front of the wall, 200 m from the source
    assert got[(100, 0)] == pytest.approx(without[(100, 0)])  # far from the wall, as is the source


def test_many_quiet_lines_reflect_like_one_loud_line():
    # no corner on a line through a sample and a receiver, where rounding would decide what is seen
    houses = houses_of(
        (-99.3, 12.2, 98.9, 24.1), (-98.7, -23.8, 30.3, -11.7), (45.4, -24.3, 99.1, -12.4), (-99.7, -70.2, 97.6, -55.1)
    )
    street = LineString([(-100, 0), (100, 0)])
    many = levels(frame([street] * 40), houses, source_noise_db=60.0)
    one = levels(frame([street]), houses, source_noise_db=60.0 + 10 * np.log10(40))
    assert max(abs(many[k] - one[k]) for k in one if k in many) < 0.2
    assert not [k for k in set(one) ^ set(many) if max(one.get(k, 0), many.get(k, 0)) > 45.2]


# ------------------------------------------------------------------ general properties
def test_sound_goes_the_same_way_in_both_directions():
    options = {"height_column": "height", "target_noise_db": 20, "reflection_max_dist": 40}
    there = levels(frame([Point(0, 0)]), SCENE, **options)[(44, -40)]
    back = levels(frame([Point(44, -40)]), SCENE, **options)[(0, 0)]
    assert there == pytest.approx(back, abs=0.05)


def test_more_reflections_never_make_it_quieter():
    runs = [levels(frame([Point(3, 4)]), SCENE, height_column="height", reflection_n=n) for n in range(4)]
    for fewer, more in zip(runs, runs[1:]):
        assert set(fewer) <= set(more)
        assert min(more[k] - fewer[k] for k in fewer) > -0.01


def test_two_reflections_are_the_default_and_threads_change_nothing():
    default = levels(frame([Point(3, 4)]), SCENE)
    assert default == levels(frame([Point(3, 4)]), SCENE, reflection_n=2, max_workers=1)
    none = levels(frame([Point(3, 4)]), SCENE, reflections=False)
    assert none == levels(frame([Point(3, 4)]), SCENE, reflection_n=0)
    assert len(none) < len(default)


@pytest.mark.parametrize("count", [-1, 1.5])
def test_a_wrong_number_of_reflections_is_refused(count):
    with pytest.raises(ValueError, match="reflection_n"):
        levels(frame([Point(3, 4)]), SCENE, reflection_n=count)
