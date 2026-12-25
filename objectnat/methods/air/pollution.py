"""Mean air pollution on a grid from roads, chimneys and areas."""

from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import map_coordinates
from scipy.signal import oaconvolve
from shapely.geometry.base import BaseGeometry

from objectnat import config
from objectnat._rust import air_kernel, air_streets  # pylint: disable=no-name-in-module
from objectnat.methods.utils.buildings import DEFAULT_HEIGHT, building_heights
from objectnat.methods.utils.inputs import check_positive, read_area, read_layer
from objectnat.methods.utils.raster import Raster
from objectnat.methods.visibility._native import geometries_to_segments

from ._chemistry import nitrogen_dioxide
from ._dispersion import mean_plume
from ._weather import check_weather, city_turbulence

logger = config.logger

PER_SECOND = 1000 / 86400  # kg a day in g a second
MICROGRAMS = 1e6
ROAD_LAYER = 5.0  # m: moving vehicles mix their exhaust up to here
STREET_REACH = 40.0  # m: buildings farther from the road do not make a street
MIN_STREET_HEIGHT = 3.0
STREET_LENGTH = 100.0  # m between crossings where the air of a street is replaced
ROOF_EXCHANGE = 1.3 / (np.sqrt(2) * np.pi)  # air exchange through the roof level over friction velocity (SIRANE)
STREET_WIND = 1.28  # mean wind along a street over friction velocity
COARSE_CELL = 100.0
HEIGHT_STEP = 1.15  # heights of sources are grouped with this ratio
# traffic by local solar hour, mean 1
TRAFFIC_HOURS = np.array(
    [0.25, 0.15, 0.12, 0.15, 0.3, 0.8, 1.4, 1.7, 1.6, 1.4, 1.3, 1.35]
    + [1.35, 1.4, 1.45, 1.55, 1.65, 1.6, 1.4, 1.1, 0.85, 0.7, 0.55, 0.4]
)


@dataclass(frozen=True)
class AirPollution:
    """
    Mean air pollution of the period covered by the weather.

    Attributes:
        concentration: Mean concentration with the background, µg/m³, near the ground.
        age: Mean time since the local pollution was emitted, seconds; ``NaN`` where there is none.
        streets: Road pieces between buildings, with ``width`` (m) between the buildings, their mean ``height`` (m)
            and ``added``, the concentration that builds up in the street on top of the surroundings, µg/m³.
        background: Background concentration, µg/m³.
    """

    concentration: Raster
    age: Raster
    streets: gpd.GeoDataFrame
    background: float
    _hours: pd.DataFrame = field(repr=False)

    def to_no2(self, ozone: float | pd.Series, *, primary_no2: float = 0.12) -> tuple[Raster, Raster]:
        """
        Split nitrogen oxides into NO2 and NO.

        Use it when the emissions and the background are nitrogen oxides expressed as NO2. Exhaust is mostly NO, which
        turns into NO2 as it meets ozone; sunlight turns some of it back. The reaction gets the time in ``age``
        and every hour its own dilution, so NO remains near the roads and in calm hours. The background is
        taken as NO2 only.

        Args:
            ozone: Ozone outside the city in µg/m³, as a mean or an hourly series with the index of the weather.
                A yearly mean of 40–60 µg/m³ is typical of middle latitudes, as an order of magnitude.
            primary_no2: Share of NO2 in the exhaust.

        Returns:
            Rasters of mean NO2 and NO, µg/m³.
        """
        if not 0 <= primary_no2 <= 1:
            raise ValueError("primary_no2 must be between 0 and 1")
        if isinstance(ozone, pd.Series):
            index = pd.DatetimeIndex(ozone.index)
            ozone = ozone.set_axis(index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC"))
            ozone = ozone.reindex(self._hours.index).to_numpy(float)
        ozone = np.broadcast_to(np.asarray(ozone, float), len(self._hours))
        if not np.isfinite(ozone).all() or (ozone < 0).any():
            raise ValueError("ozone must be known and not negative for every hour of the weather")
        values = self.concentration.values
        no2, no = nitrogen_dioxide(
            np.maximum(values - self.background, 0),
            np.nan_to_num(self.age.values, nan=7200.0),
            background=self.background,
            ozone=ozone,
            primary=primary_no2,
            weather=self._hours,
            dilution=self._hours.dilution.to_numpy(),
        )
        missing = np.isnan(values)
        return tuple(self.concentration._replace(values=np.where(missing, np.nan, v)) for v in (no2, no))


@dataclass(frozen=True)
class _Grid:
    left: float
    top: float
    cell: float
    shape: tuple[int, int]

    def deposit(self, xy: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Sum of ``amount`` of the points in each cell."""
        column, row, inside = self.locate(xy)
        index = row[inside] * self.shape[1] + column[inside]
        return np.bincount(index, amount[inside], self.shape[0] * self.shape[1]).reshape(self.shape)

    def locate(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        column = np.floor((xy[:, 0] - self.left) / self.cell).astype(np.int64)
        row = np.floor((self.top - xy[:, 1]) / self.cell).astype(np.int64)
        return column, row, (column >= 0) & (column < self.shape[1]) & (row >= 0) & (row < self.shape[0])

    def padded(self, cells: int) -> "_Grid":
        rows, columns = self.shape
        shape = (rows + 2 * cells, columns + 2 * cells)
        return _Grid(self.left - cells * self.cell, self.top + cells * self.cell, self.cell, shape)


def simulate_air_pollution(
    sources: gpd.GeoDataFrame,
    weather: pd.DataFrame,
    *,
    buildings: gpd.GeoDataFrame | None = None,
    territory: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry | None = None,
    emission_column: str = "emission",
    release_height_column: str | None = None,
    background: float = 0.0,
    cell_size: float = 10.0,
    radius: float = 15_000.0,
    hourly_profile=None,
    default_height: float | None = DEFAULT_HEIGHT,
    roughness: float = 1.0,
    receiver_height: float = 2.0,
    max_workers: int | None = None,
) -> AirPollution:
    """
    Mean concentration of an emitted substance near the ground, for example nitrogen oxides from traffic in a year.

    Every hour of the weather gives the turbulence over the city (friction velocity, stability, mixing height). The
    spread of the pollution with height follows from the wind and diffusivity profiles of that hour, solved
    numerically; sideways the plume widens with gusts, and in a weak wind it spreads in all directions. The hours add up
    to one map around a source, which is applied to all sources. Between buildings the exhaust stays longer: the
    street gets an extra concentration that depends on its width, the heights of the buildings and the emission.

    Args:
        sources: Roads (lines) and other sources (points, polygons) with their emission.
        weather: Hourly weather, usually of a whole year, with a ``DatetimeIndex`` (UTC if it has no time zone) and the
            columns ``wind_speed`` (m/s at 10 m over open country), ``wind_direction`` (degrees, where it blows from),
            ``temperature`` (°C), ``radiation`` (solar, W/m²), ``cloud_cover`` (%) and ``mixing_height`` (m). Weather
            reanalyses such as ERA5 have all of them.
        buildings: Building polygons. With them the pollution trapped in streets is added.
        territory: GeoDataFrame, GeoSeries or geometry in the CRS of sources. The grid covers the bounding box
            of the territory, including cells outside its polygon. Defaults to the bounds of the sources. Include
            sources around the territory up to ``radius``.
        emission_column: Column with the emission: kg per km of line a day for lines, kg a day for points and polygons.
        release_height_column: Column with the height of points and polygons at which the pollution is released, m, with
            the rise of the hot plume. Without it, and for lines, it is mixed up to 5 m.
        background: Concentration outside the city in µg/m³, added everywhere. For NO2 outside a large city,
            5–15 µg/m³ is a typical order of magnitude.
        cell_size: Cell of the result, m. Use 5-10 m for streets, 20-50 m for a whole city.
        radius: Sources farther than this from a place do not count, m.
        hourly_profile: 24 numbers, the relative emission of lines by hour of local solar time, or ``"constant"``.
            Default: typical city traffic. Points and polygons always emit evenly.
        default_height: Height in metres where neither ``height`` nor ``building:levels`` is known.
            Defaults to 9 m. Set to ``None`` to leave those buildings out.
        roughness: Roughness of the city, m: about 0.5 for low housing, 1 for a city, 2 for high-rise districts.
        receiver_height: Height above the ground, m.
        max_workers: Number of threads. ``None`` uses all cores.

    Returns:
        :class:`AirPollution`. Its rasters are in a local metric CRS.

    Notes:
        The buildings do not steer the wind, yards are as polluted as the air around the block, and the ground is flat.
        The result is a mean of the whole period, not a peak. Check the emissions first: they are usually the
        largest source of error.

    Examples:
        >>> roads = get_road_emissions(roads)
        >>> pollution = simulate_air_pollution(roads, weather, buildings=buildings, background=9)
        >>> no2, no = pollution.to_no2(ozone=52)
        >>> no2.plot(cmap="YlOrRd")
    """
    check_positive(cell_size=cell_size, radius=radius, roughness=roughness)
    if max_workers is not None:
        check_positive(max_workers=max_workers)
    if default_height is not None:
        check_positive(default_height=default_height)
    if background < 0 or receiver_height < 0:
        raise ValueError("background and receiver_height must not be negative")
    if radius < 3 * cell_size:
        raise ValueError("radius must be at least three cells")
    sources = read_layer(sources, "sources")
    if isinstance(buildings, (gpd.GeoDataFrame, gpd.GeoSeries)) and buildings.empty:
        buildings = None
    if buildings is not None:
        buildings = read_layer(buildings, "buildings", kinds=("Polygon",))
    if emission_column not in sources.columns:
        raise ValueError(f"sources have no column {emission_column!r}")
    if release_height_column is not None and release_height_column not in sources.columns:
        raise ValueError(f"sources have no column {release_height_column!r}")
    hours = check_weather(weather)
    area = sources.geometry
    if territory is not None:
        shape = read_area(territory, "territory", shapely_crs=sources.crs)
        if shape.is_empty or shape.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("territory must contain a non-empty polygon")
        area_crs = territory.crs if isinstance(territory, (gpd.GeoDataFrame, gpd.GeoSeries)) else sources.crs
        area = gpd.GeoSeries([shape], crs=area_crs)
    if area.empty:
        raise ValueError("there is no territory: sources are empty")
    crs = area.estimate_utm_crs()
    bounds = area.to_crs(crs).total_bounds
    columns = max(int(np.ceil((bounds[2] - bounds[0]) / cell_size - 1e-9)), 1)
    rows = max(int(np.ceil((bounds[3] - bounds[1]) / cell_size - 1e-9)), 1)
    grid = _Grid(float(bounds[0]), float(bounds[1] + rows * cell_size), float(cell_size), (rows, columns))

    turbulence = city_turbulence(hours, roughness)
    direction = hours.wind_direction.to_numpy()
    longitude = shapely.box(*area.to_crs(4326).total_bounds).centroid.x
    traffic = _hourly_rate(hourly_profile, hours.index, longitude)
    common = {"receiver": max(receiver_height, 1.05 * roughness), "roughness": roughness}
    common |= {"nearest": cell_size / 20, "radius": float(radius), "max_workers": max_workers}

    lines, others = _split_sources(sources.to_crs(crs), emission_column, release_height_column, grid)
    parts = []
    dilution = np.ones(len(hours))
    if len(lines.rate) or not others:
        plume = mean_plume(turbulence, direction, traffic, source=(0.0, ROAD_LAYER), **common)
        parts.append(_spread(lines.points, lines.rate, plume, grid, radius, max_workers))
        dilution = plume.dilution * traffic
    for release, points, rate in others:
        source = (0.0, ROAD_LAYER) if release <= ROAD_LAYER else (release * 0.9, release * 1.1)
        plume = mean_plume(turbulence, direction, np.ones(len(hours)), source=source, **common)
        parts.append(_spread(points, rate, plume, grid, radius, max_workers))
        if len(lines.rate) == 0:
            dilution = plume.dilution
    local, aged = (np.maximum(sum(p[k] for p in parts), 0) * MICROGRAMS for k in (0, 1))

    streets = gpd.GeoDataFrame({"width": [], "height": [], "added": []}, geometry=[], crs=crs, dtype=float)
    if buildings is not None and len(buildings) and len(lines.rate):
        blocks = buildings.to_crs(crs)
        heights = building_heights(blocks, default_height)
        streets, added, seconds = _street_pollution(
            lines,
            blocks.geometry.to_numpy(),
            heights,
            grid,
            float((traffic / turbulence.friction).mean()),
            crs,
            max_workers,
        )
        local = local + added
        aged = aged + added * seconds / float(turbulence.friction.mean())
    age = np.divide(aged, local, out=np.full_like(local, np.nan), where=local > 0)
    transform = (grid.cell, 0.0, grid.left, 0.0, -grid.cell, grid.top)
    kept = hours[["temperature", "radiation"]].assign(dilution=dilution / dilution.mean())
    return AirPollution(
        Raster(local + background, transform, crs),
        Raster(age, transform, crs),
        streets,
        float(background),
        kept,
    )


def _hourly_rate(profile, index, longitude) -> np.ndarray:
    """Relative emission of every hour of the weather, mean 1."""
    if isinstance(profile, str):
        if profile != "constant":
            raise ValueError('hourly_profile must be 24 numbers, "constant" or None')
        return np.ones(len(index))
    values = TRAFFIC_HOURS if profile is None else np.asarray(profile, dtype=float)
    if values.shape != (24,) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("hourly_profile must have 24 numbers, not negative and not all zero")
    rate = (values / values.mean())[np.floor(index.hour + longitude / 15 + 0.5).astype(int) % 24]
    return rate if len(index) >= 24 * 28 else rate / max(rate.mean(), 1e-9)


@dataclass(frozen=True)
class _Lines:
    """Pieces of roads: middle points, directions, lengths and emission in g/s."""

    points: np.ndarray
    along: np.ndarray
    length: np.ndarray
    rate: np.ndarray


def _split_sources(sources, emission_column, height_column, grid):
    """Pieces of lines, and points of the other sources grouped by release height, with emission in g/s."""
    emission = pd.to_numeric(sources[emission_column], errors="coerce").to_numpy(float)
    if (emission < 0).any():
        raise ValueError(f"sources column {emission_column!r} must not contain negative emissions")
    if np.isnan(emission).any():
        logger.warning("Sources without an emission are skipped")
    geometry = sources.geometry.to_numpy()
    used = np.nan_to_num(emission) > 0
    geometry, emission = geometry[used], emission[used] * PER_SECOND
    release = np.zeros(len(geometry))
    if height_column is not None:
        release = pd.to_numeric(sources[height_column], errors="coerce").fillna(0).to_numpy(float)[used]
    dimension = shapely.get_dimensions(geometry)
    lines = _pieces(geometry[dimension == 1], emission[dimension == 1] / 1000, max(grid.cell / 3, 3.0))
    points, rate, high = [], [], []
    for shape, amount, height in zip(*(v[dimension != 1] for v in (geometry, emission, release))):
        xy = _inside_points(shape, grid.cell)
        points.append(xy)
        rate.append(np.full(len(xy), amount / len(xy)))
        high.append(np.full(len(xy), height))
    if not points:
        return lines, []
    points, rate, high = np.concatenate(points), np.concatenate(rate), np.concatenate(high)
    group = np.where(high > ROAD_LAYER, np.round(np.log(np.maximum(high, 1)) / np.log(HEIGHT_STEP)), -1)
    chosen = [group == g for g in np.unique(group)]
    return lines, [(float(np.average(high[m], weights=rate[m])), points[m], rate[m]) for m in chosen]


def _pieces(lines: np.ndarray, per_metre: np.ndarray, step: float) -> _Lines:
    parts, owner = shapely.get_parts(lines, return_index=True)
    segments = np.concatenate(
        [np.empty((0, 2, 2))] + [np.stack([c[:-1], c[1:]], axis=1) for c in map(shapely.get_coordinates, parts)]
    )
    owner = np.repeat(owner, shapely.get_num_coordinates(parts) - 1)
    vector = segments[:, 1] - segments[:, 0]
    length = np.hypot(*vector.T)
    keep = length > 0
    segments, owner, vector, length = segments[keep], owner[keep], vector[keep], length[keep]
    count = np.ceil(length / step).astype(int)
    of = np.repeat(np.arange(len(count)), count)
    order = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
    points = segments[of, 0] + vector[of] * ((order + 0.5) / count[of])[:, None]
    piece = (length / np.maximum(count, 1))[of]
    return _Lines(points, (vector / length[:, None])[of], piece, per_metre[owner[of]] * piece)


def _inside_points(shape, cell) -> np.ndarray:
    """Points of a point source or a grid of points inside a polygon."""
    if shapely.get_dimensions(shape) == 0:
        return shapely.get_coordinates(shape)
    x0, y0, x1, y1 = shape.bounds
    step = max(cell, np.sqrt((x1 - x0) * (y1 - y0) / 10_000))
    x, y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    shapely.prepare(shape)
    inside = shapely.contains_xy(shape, x, y)
    if not inside.any():
        return shapely.get_coordinates(shape.representative_point())
    return np.column_stack([x[inside], y[inside]])


def _spread(points, rate, plume, grid: _Grid, radius: float, max_workers) -> tuple[np.ndarray, np.ndarray]:
    """
    Concentration and concentration times age, g/m³ and g s/m³. What is close to a source is calculated on the grid
    itself, the smooth rest on a grid of larger cells.
    """
    factor = max(int(COARSE_CELL // grid.cell), 1)
    distance = plume.distance.tolist()
    if factor == 1:
        cells = int(np.ceil(radius / grid.cell))
        emission = grid.padded(cells).deposit(points, rate)
        return tuple(
            _convolve(emission, air_kernel(table, distance, cells, grid.cell, n_threads=max_workers))
            for table in (plume.concentration, plume.age)
        )
    coarse_cell = factor * grid.cell
    inner, outer = 2 * coarse_cell, min(6 * coarse_cell, radius)
    near_cells = int(np.ceil(outer / grid.cell))
    near = grid.padded(near_cells).deposit(points, rate)
    rows, columns = grid.shape
    shape = (-(-rows // factor) + 2, -(-columns // factor) + 2)
    coarse = _Grid(grid.left - coarse_cell, grid.top + coarse_cell, coarse_cell, shape)
    far_cells = int(np.ceil(radius / coarse_cell))
    far = coarse.padded(far_cells).deposit(points, rate)
    row = (np.arange(rows) + 0.5) / factor + 0.5
    column = (np.arange(columns) + 0.5) / factor + 0.5
    place = np.meshgrid(row, column, indexing="ij")
    result = []
    for table in (plume.concentration, plume.age):
        close = _convolve(
            near, air_kernel(table, distance, near_cells, grid.cell, (inner, outer, False), n_threads=max_workers)
        )
        rest = _convolve(
            far, air_kernel(table, distance, far_cells, coarse_cell, (inner, outer, True), n_threads=max_workers)
        )
        result.append(close + map_coordinates(rest, place, order=1, mode="nearest"))
    return tuple(result)


def _convolve(emission: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if not emission.any():
        return np.zeros([n - k + 1 for n, k in zip(emission.shape, kernel.shape)])
    return oaconvolve(emission, kernel, mode="valid")


def _street_pollution(lines: _Lines, buildings, heights, grid: _Grid, slowness: float, crs, max_workers):
    """
    Extra concentration in streets. The emission of a street leaves through its roof level and with the wind along it to
    the next crossing. Returns the street pieces, the extra concentration of cells and its age times friction velocity.
    """
    known = np.isfinite(heights) & (shapely.get_dimensions(buildings) == 2)
    column, row, _ = grid.locate(lines.points)
    margin = STREET_REACH / grid.cell + 1
    close = (column >= -margin) & (column < grid.shape[1] + margin) & (row >= -margin) & (row < grid.shape[0] + margin)
    points, along = lines.points[close], lines.along[close]
    empty = np.zeros(grid.shape)
    walls, _, owner = geometries_to_segments(buildings[known], return_owner=True)
    found = air_streets(
        points,
        along,
        lines.rate[close].tolist(),
        walls,
        heights[known][owner].tolist(),
        STREET_REACH,
        n_threads=max_workers,
    )
    left, right, tall_left, tall_right, built, emission = found.T
    low = np.minimum(tall_left, tall_right)
    street = (low * built > MIN_STREET_HEIGHT) & (left + right > 2)
    points, along, left, right = points[street], along[street], left[street], right[street]
    width, height = left + right, (tall_left + tall_right)[street] / 2
    exchange = ROOF_EXCHANGE + STREET_WIND * height / STREET_LENGTH
    added = built[street] * emission[street] / (width * exchange) * slowness * MICROGRAMS
    half = (along * lines.length[close][street, None]) / 2
    pieces = shapely.linestrings(np.stack([points - half, points + half], axis=1))
    streets = gpd.GeoDataFrame({"width": width, "height": height, "added": added}, geometry=pieces, crs=crs)
    if streets.empty:
        return streets, empty, empty
    # samples across the street from wall to wall
    step = min(grid.cell / 2, 3.0)
    count = np.maximum(np.ceil(width / step), 1).astype(int)
    of = np.repeat(np.arange(len(count)), count)
    order = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
    offset = -right[of] + (order + 0.5) / count[of] * width[of]
    across = np.column_stack([-along[:, 1], along[:, 0]])
    xy = points[of] + across[of] * offset[:, None]
    covered = (lines.length[close][street] * width / count)[of]
    total = grid.deposit(xy, covered)
    value = grid.deposit(xy, covered * added[of])
    seconds = grid.deposit(xy, covered * (added * height / exchange)[of])
    # a cell that the street covers in part gets a part of it; parallel lines cover the same street again
    share = np.maximum(total, 0.7 * grid.cell**2)
    age = np.divide(seconds, value, out=np.zeros_like(value), where=value > 0)
    return streets, value / share, age
