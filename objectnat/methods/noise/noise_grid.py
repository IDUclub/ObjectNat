"""Receiver-grid noise model computed in ObjectNat's Rust extension."""

from functools import wraps
from numbers import Integral, Real
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from objectnat import config
from objectnat._rust import audible_cells, noise_grid_energy  # pylint: disable=no-name-in-module
from objectnat.methods.insolation._points import within_pairs
from objectnat.methods.noise.noise_reduce import (
    _absorption_rates,
    _reaches,
    source_values,
)
from objectnat.methods.utils.buildings import DEFAULT_HEIGHT, building_heights, osm_numbers
from objectnat.methods.utils.inputs import check_positive, legacy_arguments, read_area, read_layer
from objectnat.methods.utils.raster import grid_attrs, grid_zones, resolve_output
from objectnat.methods.utils.scene import (
    TerrainInput,
    complete_terrain,
    sample_terrain,
    terrain_context,
    warn_outside_terrain,
)
from objectnat.methods.visibility._native import geometries_to_segments

logger = config.logger

MANY_RECEIVERS = 20_000_000  # grids larger than this are computed with a warning
RECEIVER_BLOCK = 1_000_000  # receivers checked against the obstacles at once
FLOOR_MARGIN_DB = 10.0  # paths this far below the target can still add up above it
LINE_FLOOR_MARGIN_DB = 25.0  # many weak samples of a long line add up: keep more of them
MANY_FLOOR_MARGIN_DB = 30.0  # the most for many point sources
DIFFRACTION_SIMPLIFY = 0.5  # m: outline details smaller than this are no edges of their own
# A tolerance of 1 dB joins samples seen from at least this many of their radii; the error falls about as fast as the
# ratio grows.
FAR_RATIO_DB = 20.0
CORNER_OFFSET = 0.05  # m: what a corner sees is computed from this far outside it
MIN_CORNER_SINE = 0.05  # an outline turning by less than about 3 degrees has no corner there


def _cut_holes_around_sources(geometries: np.ndarray, points: np.ndarray, radius: float) -> np.ndarray:
    """Cut a ``radius`` buffer around every source from the geometries that contain it."""
    if radius <= 0 or len(geometries) == 0:
        return geometries
    geometries = geometries.copy()
    tree = shapely.STRtree(geometries)
    point_idx, geom_idx = tree.query(points, predicate="within")
    for p, g in zip(point_idx, geom_idx):
        geometries[g] = geometries[g].difference(points[p].buffer(radius, quad_segs=8))
    return geometries


def _legacy_reflections(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "reflection_n" in kwargs:
            if isinstance(kwargs.get("reflections"), (bool, np.bool_)) and not kwargs.pop("reflections"):
                kwargs["reflection_n"] = 0
            count = kwargs["reflection_n"]
            if isinstance(count, (Real, np.bool_)) and np.isfinite(count) and int(count) == count:
                kwargs["reflection_n"] = int(count)
        return function(*args, **kwargs)

    return wrapper


@_legacy_reflections
@legacy_arguments(
    renamed={
        "source_points": "sources",
        "grid_step": "cell_size",
        "source_position_buffer_r": "source_clearance",
        "standard_absorb_ratio": "default_absorb_ratio",
        "reflection_n": "reflections",
    },
    buildings="obstacles",
    terrain=True,
)
def simulate_noise_grid(
    sources: gpd.GeoDataFrame,
    obstacles: gpd.GeoDataFrame | None = None,
    source_noise_db: float | None = None,
    geometric_mean_freq_hz: float = 1000,
    *,
    territory: gpd.GeoDataFrame | gpd.GeoSeries | shapely.Geometry | None = None,
    absorb_ratio_column: str | None = None,
    default_absorb_ratio: float = 0.05,
    trees: gpd.GeoDataFrame | None = None,
    air_temperature: float = 20,
    target_noise_db: float = 40,
    db_sim_step: float = 1,
    reflections: int = 2,
    reflection_max_dist: float = 50.0,
    diffraction: bool = True,
    default_height: float | None = DEFAULT_HEIGHT,
    terrain: TerrainInput | None = None,
    source_height: float = 0.5,
    receiver_height: float = 1.5,
    ground_absorption: float | None = None,
    cell_size: float = 2.0,
    source_spacing: float | None = None,
    source_clearance: float = 0,
    tolerance_db: float = 0,
    output: Literal["zones", "receivers", "both"] = "zones",
    max_workers: int | None = None,
) -> gpd.GeoDataFrame | tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Simulate noise from point, line and polygon sources on a regular grid of receivers.

    The model follows the receiver-grid approach of engineering noise models. Every receiver collects sound energy
    from every source along:

    * the direct path, when no obstacle blocks it;
    * reflections from obstacle walls (image-source method), up to ``reflections`` on one way;
    * diffraction around one or two corners of an obstacle (vertical building edges) into its shadow, when
      ``diffraction`` is True;
    * the way over the roofs, for the direct and the reflected sound, when the obstacles have known or assumed heights.

    With ``terrain`` sources, receivers and buildings stand on the ground, and hills are in the way of the sound like
    roofs are: for the direct sound, for reflections and around corners.

    Each path loses ``20 lg r`` (geometric spreading, ``r`` in metres), air absorption ``k r`` (``k`` from
    temperature and frequency), a reflection loss ``-10 lg(1 - a)`` per
    reflection (``a`` = absorption ratio of the wall) and, through vegetation, a rate that grows
    with the frequency times the length crossed. A path around corners or over roofs also loses the barrier
    attenuation of ISO 9613-2 without the ground term, ``10 lg(3 + 40 C3 δ / λ)``: ``δ`` is how much longer than
    the straight line the path is, ``λ`` the wavelength, ``C3 = 1`` for one edge (Maekawa's formula) and
    ``(1 + (5 λ / e)²) / (1/3 + (5 λ / e)²)`` for several, the first and the last ``e`` metres apart. The
    attenuation is at most 20 dB for one edge and 25 dB for several. With ``ground_absorption`` the sound the
    ground reflects is added. Paths and sources add up as
    energies, so two equal sources give +3 dB. Receivers inside obstacles are skipped. The levels are then
    grouped into bands of ``db_sim_step`` dB and returned as polygons.

    The computation runs in parallel in ObjectNat's Rust extension.

    Args:
        sources:
            Noise sources. Points are point sources. Lines (roads, railways) are line sources, sampled
            every ``source_spacing`` metres. Polygons (industrial sites, noisy buildings) radiate from
            their outline as line sources. Optional columns ``source_noise_db`` (level at 1 m from the
            point or line, dB) and ``geometric_mean_freq_hz`` override the arguments of the same name
            per source.
        obstacles:
            Buildings, walls and other obstacles (polygons or lines). ``None`` or empty for free field.
        source_noise_db:
            Level at 1 m for sources without a ``source_noise_db`` column, dB.
        geometric_mean_freq_hz:
            Characteristic frequency for sources without a ``geometric_mean_freq_hz`` column, Hz (default 1000).
        territory:
            Polygon, GeoSeries or GeoDataFrame that limits the receivers and clips the zones. A shapely polygon
            is in the CRS of ``sources``. Sources, obstacles and trees outside the territory still affect the sound.
        absorb_ratio_column:
            Column of ``obstacles`` with the sound absorption ratio of each obstacle (0-1).
        default_absorb_ratio:
            Absorption ratio for obstacles without a value. Default 0.05 (concrete).
        trees:
            Vegetation polygons, tree points and tree rows as lines. Sound crossing vegetation is attenuated.
            Points and lines are buffered by half their ``diameter_crown`` in metres (default diameter 6 m).
        air_temperature:
            Air temperature, °C.
        target_noise_db:
            Lowest level to report, dB. Sources reach as far as their own level drops to it.
        db_sim_step:
            Width of the output level bands, dB.
        reflections:
            Largest number of reflections along a path (default 2). The second one matters in yards and narrow
            streets. Each extra reflection makes the calculation longer. ``False`` means 0 and ``True`` means 2.
        reflection_max_dist:
            Only walls closer than this to the source or to the receiver reflect, metres (default 50). Larger values
            are slower.
        diffraction:
            Bend sound around the corners of obstacles: a receiver hidden from a source but seen from a
            corner that the source sees at the edge of an obstacle gets the diffracted sound, and along the
            shadowed side of the obstacle's convex hull the sound also bends around the next corner. Corners
            are the convex vertices of the merged outlines simplified by 0.5 m, and the ends of lines.
        default_height:
            Height in metres of obstacles with neither ``height`` nor ``building:levels`` (3 m per storey).
            The default is 9 m. With ``None``, sound cannot pass over obstacles of unknown height.
        terrain:
            Bare ground heights as a :class:`Raster`, a (values, transform, CRS) tuple, a raster file path,
            or polygons with a ``height`` column. Without terrain the ground is flat. Places outside the terrain
            get the nearest known height.
        source_height:
            Height of the sources above the ground, m (default 0.5, road traffic). Used with heights or terrain.
        receiver_height:
            Height of the receivers above the ground, m (default 1.5, a person). Used with heights or terrain.
        ground_absorption:
            How soft the ground is, from 0 (asphalt, paving, water) to 1 (grass, soil). The sound reflected by the
            ground adds ``3 (1 - ground_absorption)`` dB, and as much again behind roofs, where the ground reflects
            on both sides. ``None`` (default) leaves the ground out.
        cell_size:
            Receiver spacing in metres; smaller is finer, slower and takes more memory: half the step means four
            times as many receivers. Grids of more than 20 million receivers log a warning.
        source_spacing:
            Spacing of the point samples along line and polygon sources, metres (default 5). Each
            sample gets ``source_noise_db - 10 lg(pi / s)``, so that a long line follows the line-source
            law ``source_noise_db - 10 lg d - k d`` (3 dB per doubling of distance). Closer to the line
            than about ``source_spacing`` the individual samples show. Samples of different lines closer than half
            of it are joined into one.
        source_clearance:
            Radius in metres cut out of an obstacle or tree that contains a source.
        tolerance_db:
            How much the levels may differ from the exact calculation, dB. 0 (default) is exact. With a tolerance far
            parts of lines and outlines are heard as fewer and larger samples, and only close to a receiver every
            ``source_spacing`` metres: for a whole city 0.5 is more than twice as fast and takes half the memory. More
            than 90 % of the receivers stay within the tolerance; single quiet places behind buildings can differ by a
            few dB. Point sources are never joined.
        output:
            ``"zones"`` (default) for the level bands, ``"receivers"`` for the receiver points with their exact
            levels only (no band polygons are built), ``"both"`` for the tuple ``(bands, receivers)``.
        max_workers:
            Maximum number of threads (``None`` uses all cores).

    Returns:
        GeoDataFrame with columns ``noise_level`` (upper bound of each ``db_sim_step`` band, dB) and ``geometry`` (one
        polygon per band), in the CRS of ``sources``. With ``output="receivers"`` the receivers, with
        ``output="both"`` a tuple ``(bands, receivers)``. The receivers have the exact ``noise_level`` of every
        receiver that hears at least ``target_noise_db``; their ``attrs`` record the grid, so :func:`rasterize` turns
        ``noise_level`` into a :class:`Raster`.

    Notes:
        For levels behind buildings give the heights and ``ground_absorption``: without heights the inner courtyards
        and the second row of buildings get reflected sound only. Sound that came over a roof is reflected by the walls
        of the yard as well. Not modelled: wind and temperature gradients, paths around three or more corners
        in plan, and ways that are both reflected and bent around a corner in plan.
    """
    output = resolve_output(output, "receivers")
    sources = read_layer(sources, "sources")
    obstacles = _optional_layer(obstacles, "obstacles", ("LineString", "Polygon"))
    trees = _optional_layer(trees, "trees")
    for name, value in {
        "air_temperature": air_temperature,
        "target_noise_db": target_noise_db,
        "db_sim_step": db_sim_step,
        "cell_size": cell_size,
        "reflection_max_dist": reflection_max_dist,
        "source_clearance": source_clearance,
        "tolerance_db": tolerance_db,
        "source_height": source_height,
        "receiver_height": receiver_height,
        "default_absorb_ratio": default_absorb_ratio,
        "source_spacing": 5.0 if source_spacing is None else source_spacing,
        "default_height": DEFAULT_HEIGHT if default_height is None else default_height,
        "ground_absorption": 1.0 if ground_absorption is None else ground_absorption,
    }.items():
        if not isinstance(value, Real):
            raise TypeError(f"{name} must be a number")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    spacing = 5.0 if source_spacing is None else source_spacing
    check_positive(cell_size=cell_size, db_sim_step=db_sim_step, source_spacing=spacing)
    if default_height is not None:
        check_positive(default_height=default_height)
    if ground_absorption is not None and not 0 <= ground_absorption <= 1:
        raise ValueError("ground_absorption must be between 0 (hard) and 1 (soft).")
    if not 0 <= default_absorb_ratio <= 1:
        raise ValueError("default_absorb_ratio must be between 0 and 1.")
    if isinstance(reflections, (bool, np.bool_)):
        reflections = 2 if reflections else 0
    elif not isinstance(reflections, Integral):
        raise TypeError("reflections must be an integer.")
    if reflections < 0:
        raise ValueError("reflections must be non-negative.")
    reflection_n = int(reflections) if obstacles is not None else 0
    if source_clearance < 0:
        raise ValueError("source_clearance must be non-negative.")
    if tolerance_db < 0:
        raise ValueError("tolerance_db must be non-negative.")
    if absorb_ratio_column is not None and obstacles is not None and absorb_ratio_column not in obstacles:
        raise ValueError(f"obstacles have no absorb_ratio_column {absorb_ratio_column!r}")

    original_crs = sources.crs
    if territory is not None:
        territory = read_area(territory, "territory", shapely_crs=original_crs, crs=original_crs)
        if shapely.get_dimensions(territory) != 2:
            raise ValueError("territory must contain polygonal geometry")
    if sources.empty:
        return _empty_result(original_crs, output)

    levels = source_values(sources, "source_noise_db", source_noise_db)
    freqs = source_values(sources, "geometric_mean_freq_hz", geometric_mean_freq_hz)
    if isinstance(terrain, (gpd.GeoDataFrame, gpd.GeoSeries)):
        terrain = _optional_layer(terrain, "terrain", ("Polygon",))
    local_crs, terrain_grid = terrain_context(obstacles if obstacles is not None else sources, sources, terrain)
    sources = sources.to_crs(local_crs)
    if territory is not None:
        territory = gpd.GeoSeries([territory], crs=original_crs).to_crs(local_crs).iloc[0]
    samples = _join_samples(_sample_sources(sources.geometry.values, levels, freqs, spacing), spacing / 2)
    if len(samples["xy"]) == 0:
        return _empty_result(original_crs, output)
    xy, levels, freqs = samples["xy"], samples["level"], samples["freq"]
    source_geoms = shapely.points(xy[samples["is_point"]])

    air, veg = _absorption_rates(air_temperature, freqs)
    # hard ground returns as much energy as comes straight (+3 dB), soft ground none
    ground_db = 0.0 if ground_absorption is None else 3.0 * (1 - ground_absorption)
    # one source is followed to where it alone gives the target; several add up above it from further away
    # so far that all that is left out of n points is less than a tenth of the target energy (0.4 dB); lines are
    # followed beyond their own reach anyway, sample by sample, and FLOOR_MARGIN_DB more is enough for them
    count = int(shapely.get_num_geometries(sources.geometry.values).sum())
    margin_db = min(FLOOR_MARGIN_DB + 10 * np.log10(count), MANY_FLOOR_MARGIN_DB) if count > 1 else 0.0
    # in the open, reflections may add as much as the direct sound each
    echo_db = 10 * np.log10(1 + reflection_n)
    alone_db = np.where(samples["is_point"], margin_db, min(margin_db, FLOOR_MARGIN_DB))
    lowest_db = target_noise_db - ground_db - np.maximum(alone_db, echo_db)
    reach = _reaches(samples["full_level"], lowest_db, air, samples["is_point"])
    # ways with reflections and around corners are followed, each on its own, down to the quietest that counts
    n_points = int(samples["is_point"].sum())
    floor_margin_db = max(
        min(FLOOR_MARGIN_DB + 10 * np.log10(max(n_points, 1)), MANY_FLOOR_MARGIN_DB),
        FLOOR_MARGIN_DB if n_points == len(xy) else LINE_FLOOR_MARGIN_DB,
    )
    floor_db = target_noise_db - ground_db - floor_margin_db
    reflection_reach = _reaches(levels, floor_db, air, True)

    # receiver grid over the reach of the sources; obstacles and trees outside it cannot matter
    low, high = xy.min(axis=0) - reach.max(), xy.max(axis=0) + reach.max()
    if count > 1:
        low, high = _audible_extent(low, high, xy, levels, air, target_noise_db - ground_db - echo_db, max_workers)
    cell_size = float(cell_size)
    first = np.floor(low / cell_size).astype(int)
    last = np.floor(high / cell_size).astype(int)
    # Paths can cross the full audible extent even when the receivers are restricted.
    path_area = shapely.box(*(first * cell_size - cell_size), *(high + cell_size))
    if territory is not None:
        if not territory.intersects(path_area):
            return _empty_result(original_crs, output)
        bounds = territory.bounds
        first = np.maximum(first, np.ceil(np.nextafter(np.array(bounds[:2]) / cell_size, -np.inf)).astype(int))
        last = np.minimum(last, np.floor(np.nextafter(np.array(bounds[2:]) / cell_size, np.inf)).astype(int))
    nx, ny = last - first + 1
    if min(nx, ny) <= 0:
        return _empty_result(original_crs, output)
    x0, y0 = first * cell_size
    gx = (first[0] + np.arange(nx)) * cell_size
    gy = (first[1] + np.arange(ny)) * cell_size
    if nx * ny > MANY_RECEIVERS:
        logger.warning(
            f"The noise grid has {nx * ny / 1e6:.0f} million receivers ({nx} x {ny}, {nx * cell_size / 1000:.1f} x "
            f"{ny * cell_size / 1000:.1f} km): the calculation may take long and need a lot of memory. "
            f"Increase cell_size (now {cell_size:g} m) or raise target_noise_db (now {target_noise_db:g} dB)."
        )

    if terrain_grid is not None:
        terrain_grid = complete_terrain(terrain_grid)
    tops = None if terrain_grid is None else np.empty(0)  # tops of the walls, for sound over roofs and hills
    # obstacles -> walls with reflection losses
    if obstacles is not None:
        obstacles = obstacles.to_crs(local_crs)
        obstacles = obstacles.iloc[obstacles.sindex.query(path_area, predicate="intersects")]
    if obstacles is not None and len(obstacles):
        absorb = np.full(len(obstacles), float(default_absorb_ratio))
        if absorb_ratio_column is not None:
            column = obstacles[absorb_ratio_column]
            present = column.notna().to_numpy()
            absorb[present] = pd.to_numeric(column[present], errors="coerce").to_numpy(dtype=float)
            if not ((0 <= absorb) & (absorb <= 1)).all():
                raise ValueError(
                    f"obstacles absorb_ratio_column {absorb_ratio_column!r} must contain numbers in [0, 1]"
                )
        obstacle_geoms = _cut_holes_around_sources(obstacles.geometry.values, source_geoms, source_clearance)
        segments, one_sided, owner = geometries_to_segments(obstacle_geoms, return_owner=True)
        wall_loss = -10 * np.log10(np.clip(1 - absorb[owner], 1e-6, 1))
        heights = building_heights(obstacles, default_height, name="obstacles")
        if terrain_grid is not None or np.isfinite(heights).any():
            tops = np.where(np.isnan(heights), np.inf, heights)[owner]
        if terrain_grid is not None:  # buildings stand on the ground at a point inside them, as in the other methods
            at = shapely.get_coordinates(shapely.point_on_surface(obstacles.geometry.values))
            tops = tops + sample_terrain(terrain_grid, at, clamp=True)[owner]
        obstacle_union = shapely.union_all(obstacle_geoms)
        # corners of the merged outlines: where buildings touch, their facades run on without an edge
        merged = shapely.get_parts(obstacle_union)
        corners, links = _diffraction_corners(merged) if diffraction else (np.empty((0, 8)), None)
    else:
        obstacle_geoms = np.empty(0, dtype=object)
        segments, one_sided, wall_loss = np.empty((0, 4)), np.empty(0, dtype=bool), np.empty(0)
        obstacle_union = shapely.Polygon()
        corners, links = np.empty((0, 8)), None

    # vegetation -> boundaries of non-overlapping polygons
    tree_segments = np.empty((0, 4))
    if trees is not None:
        trees = trees.to_crs(local_crs)
        tree_geoms = trees.geometry.to_numpy(copy=True)
        buffered = shapely.get_dimensions(tree_geoms) < 2
        if buffered.any():
            diameter = osm_numbers(trees["diameter_crown"]) if "diameter_crown" in trees else np.full(len(trees), 6.0)
            radius = np.where(diameter[buffered] > 0, diameter[buffered] / 2, 3.0)
            tree_geoms[buffered] = shapely.buffer(tree_geoms[buffered], radius)
        tree_geoms = tree_geoms[shapely.intersects(tree_geoms, path_area)]
        tree_geoms = _cut_holes_around_sources(tree_geoms, source_geoms, source_clearance)
        merged = shapely.get_parts(shapely.union_all(tree_geoms))
        merged = merged[shapely.get_type_id(merged) == 3]
        tree_segments, _ = geometries_to_segments(merged)

    active = np.ones((ny, nx), dtype=bool)
    if territory is not None:
        shapely.prepare(territory)
    if len(obstacle_geoms) or territory is not None:
        block = max(1, RECEIVER_BLOCK // nx)
        for first_row in range(0, ny, block):
            rows = gy[first_row : first_row + block]
            xy_rows = np.column_stack([np.tile(gx, len(rows)), np.repeat(rows, nx)])
            active_rows = active[first_row : first_row + block].ravel()
            if territory is not None:
                active_rows[:] = shapely.intersects_xy(territory, *xy_rows.T)
            if len(obstacle_geoms):
                inside, _ = within_pairs(obstacle_geoms, xy_rows, gx=gx, gy=rows, max_workers=max_workers)
                active_rows[inside] = False
        if not active.any():
            return _empty_result(original_crs, output)

    # local coordinates keep the kernel's arithmetic precise
    shift = np.array([x0, y0])
    shifted = segments.copy()
    if len(shifted):
        shifted[:, :2] -= shift
        shifted[:, 2:] -= shift
    shifted_trees = tree_segments.copy()
    if len(shifted_trees):
        shifted_trees[:, :2] -= shift
        shifted_trees[:, 2:] -= shift
    ground = {}
    if terrain_grid is not None:
        z, tx0, ty0, sx, sy = terrain_grid
        ground = {"terrain": z, "terrain_grid": (float(tx0 - x0), float(ty0 - y0), float(sx), float(sy))}
    # a sample too quiet to follow on its own is not heard directly either
    reach = np.minimum(reach, 1.01 * reflection_reach)
    rings = None
    if tolerance_db > 0 and not samples["is_point"].all():
        values = {"level": levels, "air": air, "veg": veg, "freq": freqs, "reach": reach, "echo": reflection_reach}
        merged, rings = _merge_far_samples(
            {"xy": xy - shift, **values}, samples["is_point"], 2 * spacing, FAR_RATIO_DB / tolerance_db
        )
        xy = merged["xy"] + shift
        levels, air, veg, freqs, reach, reflection_reach = (merged[name] for name in values)
    speed_of_sound = 331.3 + 0.606 * air_temperature  # m/s
    energy = noise_grid_energy(
        np.ascontiguousarray(xy - shift),
        np.ascontiguousarray(levels, dtype=float),
        np.ascontiguousarray(air, dtype=float),
        np.ascontiguousarray(veg, dtype=float),
        np.ascontiguousarray(reach, dtype=float),
        np.ascontiguousarray(shifted, dtype=float),
        np.ascontiguousarray(one_sided, dtype=bool),
        np.ascontiguousarray(wall_loss, dtype=float),
        np.ascontiguousarray(shifted_trees, dtype=float),
        (0.0, 0.0, float(cell_size), nx, ny),
        active.ravel(),
        reflection_n=reflection_n,
        reflection_max_dist=float(reflection_max_dist),
        floor_db=float(floor_db),
        needed_db=float(target_noise_db),
        n_threads=max_workers,
        reflection_reach=np.ascontiguousarray(reflection_reach, dtype=float),
        corners=np.ascontiguousarray(corners - np.tile(shift, 4), dtype=float) if len(corners) else None,
        corner_links=np.ascontiguousarray(links, dtype=np.int64) if len(corners) else None,
        wavelength=np.ascontiguousarray(speed_of_sound / freqs, dtype=float),
        tops=np.ascontiguousarray(tops, dtype=float) if tops is not None else None,
        source_height=float(source_height),
        receiver_height=float(receiver_height),
        ground_gain=float(10 ** (ground_db / 10)),
        rings=rings,
        **ground,
    ).ravel()

    with np.errstate(divide="ignore"):
        level = 10 * np.log10(energy)
    heard = np.flatnonzero(level >= target_noise_db)
    level = level[heard]
    xy_heard = np.column_stack([gx[heard % nx], gy[heard // nx]])
    if terrain_grid is not None:
        warn_outside_terrain(terrain_grid, xy_heard)
    if output != "receivers":
        bands = _level_bands(xy_heard, level, target_noise_db, db_sim_step, cell_size, obstacle_union, territory)
        bands = gpd.GeoDataFrame(bands, geometry="geometry", crs=local_crs).to_crs(original_crs)
        if output == "zones":
            return bands
    points = gpd.GeoDataFrame({"noise_level": level}, geometry=shapely.points(xy_heard), crs=local_crs)
    points = points.to_crs(original_crs)
    points.attrs.update(grid_attrs(local_crs, cell_size, (x0, y0)))
    return points if output == "receivers" else (bands, points)


def _optional_layer(data, name, kinds=("Point", "LineString", "Polygon")):
    if data is None or (isinstance(data, (gpd.GeoDataFrame, gpd.GeoSeries)) and data.empty):
        return None
    layer = read_layer(data, name, kinds=kinds)
    return None if layer.empty else layer


def _empty_result(crs, output):
    empty = gpd.GeoDataFrame({"noise_level": np.empty(0)}, geometry=[], crs=crs)
    return (empty, empty.copy()) if output == "both" else empty


def _diffraction_corners(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Vertical edges that sound bends around, as rows ``x, y`` of the corner, of its previous and of its next
    vertex and of a point ``CORNER_OFFSET`` metres outside it: the convex corners of polygon outlines (outer
    and courtyard rings, simplified by ``DIFFRACTION_SIMPLIFY``) and the ends and bends of lines. A corner whose
    outside point lies in an obstacle is no free edge and is left out. Also returns, for the corners on the
    convex hull of an outline, the rows of the neighbouring hull corners on the previous and the next side
    (``-1`` otherwise): the way sound goes around an obstacle from corner to corner.
    """
    parts = shapely.get_parts(geometries)
    types = shapely.get_type_id(parts)
    rows, links = [np.empty((0, 8))], [np.empty((0, 2), dtype=np.int64)]
    count = 0
    polygons = parts[types == 3]
    if len(polygons):
        outlines = shapely.orient_polygons(shapely.simplify(polygons, DIFFRACTION_SIMPLIFY))
        outlines = outlines[~shapely.is_empty(outlines)]
        # oriented rings have the obstacle on their left
        rings, ring_outline = shapely.get_rings(outlines, return_index=True)
        exterior = np.r_[True, ring_outline[1:] != ring_outline[:-1]]
        for ring, is_exterior in zip(rings, exterior):
            xy = shapely.get_coordinates(ring)[:-1]
            corners, _ = _vertex_corners(xy, closed=True, two_sided=False)
            hull_links = np.full((len(corners), 2), -1, dtype=np.int64)
            if is_exterior and len(corners) > 2:
                # hull vertices are corners of the outline: link each to the hull corners beside it
                hull = shapely.get_coordinates(shapely.convex_hull(shapely.polygons(xy)))[:-1]
                rows_at = {tuple(p): count + k for k, p in enumerate(corners[:, :2])}
                on_hull = [rows_at[tuple(p)] for p in hull if tuple(p) in rows_at]
                if len(on_hull) > 2:
                    on_hull = np.asarray(on_hull)
                    # rows follow the ring, so hull order around the ring decides which side is "previous"
                    order = np.argsort(on_hull)
                    sequence = on_hull[order]
                    hull_links[sequence - count] = np.column_stack([np.roll(sequence, 1), np.roll(sequence, -1)])
            links.append(hull_links)
            rows.append(corners)
            count += len(corners)
    for line in parts[np.isin(types, (1, 2))]:
        xy = shapely.get_coordinates(line)
        closed = len(xy) > 3 and np.allclose(xy[0], xy[-1])
        corners, _ = _vertex_corners(xy[:-1] if closed else xy, closed=closed, two_sided=True)
        links.append(np.full((len(corners), 2), -1, dtype=np.int64))
        rows.append(corners)
        count += len(corners)
    corners, links = np.vstack(rows), np.vstack(links)
    if len(corners):
        inside, _ = shapely.STRtree(geometries).query(shapely.points(corners[:, 6:8]), predicate="intersects")
        free = np.ones(len(corners), dtype=bool)
        free[inside] = False
        renumber = np.where(free, np.cumsum(free) - 1, -1)
        links = np.where(links >= 0, renumber[np.maximum(links, 0)], -1)
        corners, links = corners[free], links[free]
    return corners, links


def _vertex_corners(xy: np.ndarray, *, closed: bool, two_sided: bool) -> tuple[np.ndarray, np.ndarray]:
    """Corner rows (see :func:`_diffraction_corners`) of the vertices of one ring or line, and which vertices
    they are."""
    if len(xy) < 2:
        return np.empty((0, 8)), np.zeros(len(xy), dtype=bool)
    if closed:
        prev, nxt = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
    else:  # the ends of a line have one neighbour, given as both
        prev, nxt = np.vstack([xy[1:2], xy[:-1]]), np.vstack([xy[1:], xy[-2:-1]])
    to_prev, to_next = prev - xy, nxt - xy
    length_prev, length_next = np.hypot(*to_prev.T), np.hypot(*to_next.T)
    ok = (length_prev > 1e-9) & (length_next > 1e-9)
    u_prev = to_prev / np.where(ok, length_prev, 1.0)[:, None]
    u_next = to_next / np.where(ok, length_next, 1.0)[:, None]
    sine = u_prev[:, 1] * u_next[:, 0] - u_prev[:, 0] * u_next[:, 1]  # > 0: a left turn
    convex = np.abs(sine) > MIN_CORNER_SINE if two_sided else sine > MIN_CORNER_SINE
    keep = ok & (convex | np.all(prev == nxt, axis=1))
    away = -(u_prev + u_next)[keep]  # from the corner away from the obstacle
    outside = xy[keep] + CORNER_OFFSET * away / np.hypot(*away.T)[:, None]
    return np.hstack([xy[keep], prev[keep], nxt[keep], outside]), keep


def _line_level_offset(spacing: float) -> float:
    """
    dB to subtract from a line's level for each of its point samples ``spacing`` metres apart, so that
    the samples of a long line add up to the line law ``L - 10 lg d`` at distance ``d``: ``10 lg(pi / s)``
    (the energy sum of samples ``s`` apart seen from ``d`` tends to ``pi / (s d)``).
    """
    return float(10 * np.log10(np.pi / spacing))


def _sample_sources(geometries: np.ndarray, levels: np.ndarray, freqs: np.ndarray, spacing: float) -> dict:
    """
    Point sources as they are; lines sampled every ``spacing`` metres; polygons radiate from their outline
    (0.1 m outside). Line samples get calibrated levels.
    """
    parts, owner = shapely.get_parts(geometries, return_index=True)
    types = shapely.get_type_id(parts)
    point_mask = types == 0
    polygon_mask = types == 3
    lines = parts.copy()
    if polygon_mask.any():
        lines[polygon_mask] = shapely.boundary(shapely.buffer(parts[polygon_mask], 0.1, quad_segs=1))
    lines, line_inner = shapely.get_parts(lines[~point_mask], return_index=True)
    line_owner = owner[~point_mask][line_inner]
    keep = np.isin(shapely.get_type_id(lines), (1, 2))
    lines, line_owner = lines[keep], line_owner[keep]

    xy = [shapely.get_coordinates(parts[point_mask])]
    level = [levels[owner[point_mask]]]
    full_level = [levels[owner[point_mask]]]
    freq = [freqs[owner[point_mask]]]
    is_point = [np.ones(point_mask.sum(), dtype=bool)]
    owners = [owner[point_mask]]
    lengths = shapely.length(lines)
    for line, length, src in zip(lines, lengths, line_owner):
        if length <= 0:
            continue
        n = max(1, int(np.ceil(length / spacing)))
        step = length / n
        pts = shapely.line_interpolate_point(line, (np.arange(n) + 0.5) * step)
        xy.append(shapely.get_coordinates(pts))
        level.append(np.full(n, levels[src] - _line_level_offset(step)))
        full_level.append(np.full(n, levels[src]))
        freq.append(np.full(n, freqs[src]))
        is_point.append(np.zeros(n, dtype=bool))
        owners.append(np.full(n, src))
    return {
        "xy": np.vstack(xy),
        "level": np.concatenate(level),
        "full_level": np.concatenate(full_level),
        "freq": np.concatenate(freq),
        "is_point": np.concatenate(is_point),
        "owner": np.concatenate(owners),
    }


def _join_samples(samples: dict, cell: float) -> dict:
    """
    One sample instead of several lines' samples of one frequency in a square of ``cell`` metres, with their energy
    and in their middle. Routes that share a street are heard as one: apart, each of them would be too quiet to follow
    its reflections as far as those of the whole street matter.
    """
    line = ~samples["is_point"]
    if not line.any() or (samples["owner"][line] == samples["owner"][line][0]).all():
        return samples
    xy, energy = samples["xy"][line], 10 ** (samples["level"][line] / 10)
    keys = np.column_stack([np.floor(xy / cell), samples["freq"][line]])
    _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    total = np.bincount(group, energy)
    middle = np.column_stack([np.bincount(group, energy * xy[:, k]) / total for k in (0, 1)])
    joined = {
        "xy": middle,
        "level": 10 * np.log10(total),
        "full_level": 10 * np.log10(np.bincount(group, 10 ** (samples["full_level"][line] / 10))),
        "freq": samples["freq"][line][first],
        "is_point": np.zeros(len(first), dtype=bool),
        "owner": samples["owner"][line][first],
    }
    return {name: np.concatenate([values[~line], joined[name]]) for name, values in samples.items()}


def _merge_far_samples(samples: dict, is_point: np.ndarray, cell: float, ratio: float) -> tuple[dict, np.ndarray]:
    """
    Adds larger samples of the lines for receivers far away: the samples of one frequency in a square as one, in
    their middle and with their energy, for squares of ``cell`` metres, twice as large and so on. A sample is for
    receivers at least ``ratio`` times its radius away for which the larger sample it is a part of is still too close,
    so every receiver hears every metre of a street once.

    Returns the samples with the larger ones behind the given ones, and the rows ``rings`` of ``noise_grid_energy``.
    """
    same = ["air", "veg", "freq"]  # equal for one frequency
    largest = ["reach", "echo"]
    added = [samples]
    rings = np.tile([0.0, np.inf, 0.0, 0.0, np.inf, 1.0], (len(is_point), 1))
    row = np.flatnonzero(~is_point)  # the samples to join next, as rows of all
    now = {name: values[row] for name, values in samples.items()}
    now["energy"] = now["loudest"] = 10 ** (now["level"] / 10)
    now["radius"] = now["near"] = np.zeros(len(row))
    key = np.floor((now["xy"] - samples["xy"].min(axis=0)) / cell).astype(np.int64)
    while len(row):
        _, first, group, size = np.unique(
            np.column_stack([now["freq"], key]), axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        group = group.ravel()
        energy = np.bincount(group, now["energy"])
        middle = np.column_stack([np.bincount(group, now["energy"] * now["xy"][:, k]) / energy for k in (0, 1)])
        gap = np.hypot(*(now["xy"] - middle[group]).T)
        top = {"xy": middle, "level": 10 * np.log10(energy), "energy": energy, **{k: now[k][first] for k in same}}
        for name in ("radius", "near", "loudest", *largest):
            top[name] = np.zeros(len(size))
            np.maximum.at(top[name], group, now[name] + (gap if name in ("radius", "near") else 0.0))
        # where a sample takes over, the larger ones it is a part of still do not, and its own parts could
        top["near"] = np.maximum(top["near"], ratio * top["radius"])
        joined = size > 1
        made = joined & (top["near"] < top["reach"])

        part = made[group]
        near = top["near"][group[part]]
        rings[row[part], 1:5] = np.column_stack([near + gap[part], middle[group[part]], near])
        count = (energy / top["loudest"])[made]
        row = np.where(made, len(rings) + np.cumsum(made) - 1, row[first])
        rings = np.vstack([rings, np.tile([0.0, np.inf, 0.0, 0.0, np.inf, 1.0], (len(count), 1))])
        rings[len(rings) - len(count) :, [0, 5]] = np.column_stack([top["near"][made], count])
        added.append({name: top[name][made] for name in samples})

        # a single sample goes on as it is, a square that would be too large for its reach does not
        for name in ("xy", "level"):
            top[name][~joined] = now[name][first][~joined]
        keep = made | ~joined
        row, key = row[keep], key[first][keep]
        now = {name: values[keep] for name, values in top.items()}
        if (key == 0).all() and len(np.unique(now["freq"])) == len(row):
            break
        key //= 2
    return {name: np.concatenate([values[name] for values in added]) for name in samples}, rings


def _audible_extent(
    low, high, xy, levels, air, target: float, max_workers: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds within ``low``-``high`` outside which all sources together stay below ``target`` in the open."""
    cells = 64
    size = (high - low) / cells
    if not (size > 0).all():
        return low, high
    row, col = np.divmod(np.arange(cells * cells), cells)
    corner = low + np.column_stack([col, row]) * size
    upper = corner + size
    needed = 10 ** (target / 10)
    state = audible_cells(xy, levels, air, corner, upper, needed, max_workers)
    heard = state == 1
    uncertain = state == 2
    if uncertain.any():
        heard[uncertain] = _extent_energy(corner[uncertain], upper[uncertain], xy, levels, air) >= needed
    if not heard.any():
        return low, high
    return corner[heard].min(axis=0), corner[heard].max(axis=0) + size


def _extent_energy(corner, upper, xy, levels, air):
    # Keep the original summation for cells too close to the threshold.
    energy = np.zeros(len(corner))
    for start in range(0, len(xy), 256):
        part = slice(start, start + 256)
        # the distance from every source to the nearest point of the cell
        gap = np.clip(xy[None, part], corner[:, None], upper[:, None]) - xy[None, part]
        distance = np.maximum(np.hypot(gap[..., 0], gap[..., 1]), 1.0)
        energy += (10 ** ((levels[part] - air[part] * distance) / 10) / distance**2).sum(axis=1)
    return energy


def _level_bands(
    xy: np.ndarray, level: np.ndarray, target_db: float, step: float, cell: float, obstacles_union, territory
) -> pd.DataFrame:
    """Merge receiver cells into one polygon per level band (labelled by the band's upper bound)."""
    if len(xy) == 0:
        return pd.DataFrame({"noise_level": pd.Series(dtype=float), "geometry": pd.Series(dtype=object)})
    label = target_db + step * np.ceil(np.round((level - target_db) / step, 9))
    zones = grid_zones(xy, label, cell, obstacles_union)[::-1]
    if territory is not None:
        clipped = []
        for value, geometry in zones:
            geometry = geometry.intersection(territory)
            if geometry.geom_type == "GeometryCollection":
                geometry = geometry.buffer(0)
            if not geometry.is_empty and geometry.area > 0:
                clipped.append((value, geometry))
        zones = clipped
    return pd.DataFrame(
        {"noise_level": np.array([value for value, _ in zones], dtype=float), "geometry": [geom for _, geom in zones]}
    )
