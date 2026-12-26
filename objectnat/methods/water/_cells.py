"""Select and assemble the river and open water cells used by transport."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shapely as sh
from scipy.sparse import coo_matrix, csgraph
from shapely.ops import substring

from ._basins import BasinGrid, basin_grid

OUT = 2**32 - 1
MIN_FLOW = 1e-6
BASIN_CURRENT_FLOW = 1e-3


@dataclass
class _Sides:
    """Batch the sides shared by river and basin cells."""

    sources: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    flows: list = field(default_factory=list)
    mixing: list = field(default_factory=list)
    behind: list = field(default_factory=list)

    def add(self, sources, targets, flows, mixing=0.0, behind=OUT):
        """Add one or more sides, broadcasting constant values along the batch."""
        count = len(sources)
        self.sources.append(sources)
        self.targets.append(np.broadcast_to(targets, (count,)))
        self.flows.append(np.broadcast_to(flows, (count,)))
        self.mixing.append(np.broadcast_to(mixing, (count,)))
        self.behind.append(np.broadcast_to(behind, (count,)))

    def arrays(self):
        """Return the sides in the form accepted by the transport solver."""
        return (
            np.column_stack([np.concatenate(self.sources), np.concatenate(self.targets)]).astype(np.uint32),
            np.concatenate(self.flows).astype(float),
            np.concatenate(self.mixing).astype(float),
            np.concatenate(self.behind).astype(np.uint32),
        )


@dataclass(frozen=True)
class RiverCells:
    """Cell ranges of the selected reaches."""

    reaches: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray
    owner: np.ndarray
    lengths: np.ndarray
    positions: np.ndarray

    def locate(self, reach, fraction):
        """Find the cell at a fraction of the way along its selected reach."""
        position = self.positions[reach]
        count = self.counts[position]
        return self.offsets[position] + min(int(fraction * count), count - 1)

    def geometries(self, reaches, cells):
        """Return flow-oriented river pieces for the given cell indices."""
        owners = self.owner[cells]
        start = (cells - self.offsets[owners]) / self.counts[owners]
        stop = start + 1 / self.counts[owners]
        lines = reaches.geometry.array[self.reaches[owners]]
        return [substring(line, a, b, normalized=True) for line, a, b in zip(lines, start, stop)]


@dataclass(frozen=True)
class BasinCells:
    """A basin grid and the position of its wet cells in the transport arrays."""

    grid: BasinGrid
    offset: int

    @property
    def cells(self):
        """Slice selecting all of the basin's wet cells."""
        return slice(self.offset, self.offset + self.grid.wet.sum())


@dataclass(frozen=True)
class TransportCells:
    """Volumes, sides and cell mappings for the native transport solver."""

    river: RiverCells
    basins: dict[int, BasinCells]
    volume: np.ndarray
    sides: np.ndarray
    flow: np.ndarray
    mixing: np.ndarray
    behind: np.ndarray

    def time_step(self, seconds, cell_length):
        """Use the halved fifth-percentile limit, ignoring short river cells."""
        load = np.zeros(len(self.volume))
        for side, sign in ((0, 1), (1, -1)):
            cells = self.sides[:, side]
            inside = cells != OUT
            np.add.at(load, cells[inside], np.maximum(sign * self.flow[inside], 0))
        limit = 0.45 * self.volume / np.maximum(load, 1e-12)
        river_count = self.river.offsets[-1]
        river = limit[:river_count][(self.river.lengths > cell_length / 2) & (load[:river_count] > 1e-3)]
        open_water = limit[river_count:][load[river_count:] > 1e-3]
        quantiles = [np.quantile(group, 0.05) for group in (river, open_water) if len(group)]
        step = float(np.clip(min(quantiles, default=np.inf) * 0.5, 10, 900))
        steps = int(np.ceil(seconds / step))
        return seconds / steps, steps


def locate_spills(network, points):
    """Find the nearest river or open water body for each spill."""
    reach = np.full(len(points), -1)
    body = np.full(len(points), -1)
    distance = np.full(len(points), np.inf)
    for geometry, indices in ((network.reaches.geometry, reach), (network.open_water.geometry, body)):
        pairs, distances = sh.STRtree(geometry.array).query_nearest(points, return_distance=True, all_matches=False)
        point_ids, water_ids = pairs
        nearer = distances <= distance[point_ids]
        point_ids = point_ids[nearer]
        indices[point_ids] = water_ids[nearer]
        distance[point_ids] = distances[nearer]
    reach[body >= 0] = -1
    return reach, body, distance


def _downstream(network, release_reaches, release_bodies, fractions, seconds):
    """Keep reachable reaches and basin nodes. Parallel reaches use the fastest travel time."""
    reaches = network.reaches
    u, v = reaches.u.to_numpy(), reaches.v.to_numpy()
    travel = np.maximum(reaches.length_meter.to_numpy() / reaches.velocity.to_numpy(), 1e-3)
    active = reaches.discharge.to_numpy() > MIN_FLOW
    ordered = np.lexsort((travel, v, u))
    ordered = ordered[active[ordered]]
    _, first = np.unique(np.column_stack([u[ordered], v[ordered]]), axis=0, return_index=True)
    edges = ordered[first]
    # A virtual source starts each search at its release location along the reach.
    body = network.nodes.body.to_numpy()
    count = len(body)
    start_time = np.full(count, np.inf)
    flowing = active[release_reaches]
    downstream = release_reaches[flowing]
    np.minimum.at(start_time, v[downstream], travel[downstream] * (1 - fractions[flowing]))
    start_time[(body >= 0) & np.isin(body, release_bodies)] = 0
    starts = np.flatnonzero(np.isfinite(start_time))
    graph = coo_matrix(
        (
            np.r_[travel[edges], start_time[starts]],
            (np.r_[u[edges], np.full(len(starts), count)], np.r_[v[edges], starts]),
        ),
        (count + 1, count + 1),
    ).tocsr()
    distance = csgraph.dijkstra(graph, indices=count, limit=seconds * 1.6)
    hit = np.isfinite(distance[:count])
    keep = hit[u] & active
    keep[release_reaches] = True
    return hit, np.flatnonzero(keep)


def _river_cells(reaches, selected, step):
    lengths = reaches.length_meter.to_numpy()[selected]
    desired = np.clip((reaches.dispersion / reaches.velocity).to_numpy()[selected], step, 1000.0)
    counts = np.maximum(np.round(lengths / desired), 1).astype(int)
    offsets = np.r_[0, np.cumsum(counts)]
    owner = np.repeat(np.arange(len(selected)), counts)
    positions = np.full(len(reaches), -1)
    positions[selected] = np.arange(len(selected))
    return RiverCells(selected, offsets, counts, owner, (lengths / counts)[owner], positions)


def _river_sides(sides, network, river, step):
    """Add internal river sides, discharge splits and outlets."""
    rows = network.reaches.iloc[river.reaches]
    first, last, owner = river.offsets[:-1], river.offsets[1:] - 1, river.owner
    u, v, flow = (rows[key].to_numpy() for key in ("u", "v", "discharge"))
    area = (rows.width * rows.depth).to_numpy()
    dispersion = area * rows.dispersion.to_numpy()
    inner = np.ones(river.offsets[-1], bool)
    inner[last] = False
    indices = np.flatnonzero(inner)
    mixing = dispersion[owner] / np.maximum(river.lengths, step / 2)
    behind = np.where(indices > first[owner[indices]], indices - 1, OUT)
    sides.add(indices, indices + 1, flow[owner[indices]], mixing[indices], behind)

    body = network.nodes.body.to_numpy()
    reaches = network.reaches
    outflow = np.bincount(reaches.u, reaches.discharge, minlength=len(body))
    incoming = pd.DataFrame({"node": v, "index": np.arange(len(rows))})
    outgoing = pd.DataFrame({"node": u, "target": np.arange(len(rows))})
    joined = incoming[body[v] < 0].merge(outgoing, on="node")
    source, target = joined["index"].to_numpy(), joined.target.to_numpy()
    total = outflow[joined.node]
    split = np.divide(flow[source] * flow[target], total, out=np.zeros(len(joined)), where=total > MIN_FLOW)
    greatest = np.maximum(flow[source], flow[target])
    fraction = np.divide(split, greatest, out=np.zeros_like(split), where=greatest > MIN_FLOW)
    mixing = np.minimum(dispersion[source], dispersion[target]) / step * fraction
    behind = np.where(river.counts[source] > 1, last[source] - 1, OUT)
    sides.add(last[source], first[target], split, mixing, behind)

    sink = (body[v] < 0) & (outflow[v] <= MIN_FLOW)
    sides.add(last[sink], OUT, flow[sink])
    return area[owner] * river.lengths


def _grid_sides(sides, grid, indices, drift):
    """Add sides between neighboring wet cells, with optional film drift."""
    dispersion = 0.00032 * (10 * grid.step) ** 1.1
    for axis, current in enumerate((grid.qy, grid.qx)):
        cells = np.swapaxes(indices, 0, axis)
        depth = np.swapaxes(grid.depth, 0, axis)
        current = np.swapaxes(current, 0, axis)
        lower, upper = cells[:-1], cells[1:]
        wet = (lower >= 0) & (upper >= 0)
        speed = drift[1 - axis]
        lower_depth, upper_depth = depth[:-1][wet], depth[1:][wet]
        flow = current[1:][wet] + speed * grid.step * (lower_depth if speed > 0 else upper_depth)
        before = np.pad(cells, ((1, 1), (0, 0)), constant_values=-1)
        behind = np.where(flow >= 0, before[:-3][wet], before[3:][wet])
        donor = np.where(flow >= 0, lower[wet], upper[wet])
        sides.add(
            lower[wet],
            upper[wet],
            flow,
            dispersion * np.minimum(lower_depth, upper_depth),
            np.where(behind >= 0, behind, donor),
        )

    level = grid.level & grid.wet
    rows, cols = np.nonzero(level)
    qx = np.pad(grid.qx, ((0, 0), (0, 1)))
    qy = np.pad(grid.qy, ((0, 1), (0, 0)))
    net = qx[rows, cols] - qx[rows, cols + 1] + qy[rows, cols] - qy[rows + 1, cols]
    sides.add(indices[level], OUT, np.maximum(net, 0) + np.hypot(*drift) * grid.step * grid.depth[level])


def _river_mouths(sides, river, basin_indices, incoming, outgoing, flow):
    first, last = river.offsets[:-1], river.offsets[1:] - 1
    into, out = river.positions[incoming], river.positions[outgoing]
    keep_in, keep_out = into >= 0, out >= 0
    cells_in, cells_out = basin_indices[: len(incoming)], basin_indices[len(incoming) :]
    sides.add(last[into[keep_in]], cells_in[keep_in], flow[incoming[keep_in]])
    sides.add(cells_out[keep_out], first[out[keep_out]], flow[outgoing[keep_out]])


@dataclass(frozen=True)
class GridOptions:
    """Settings shared by all selected open water grids."""

    wind: np.ndarray
    floating: bool
    coriolis: float
    step: float | None
    mixed_layer: float
    max_workers: int | None = None


def _basin_cells(network, river, sides, hit, options):
    reaches, nodes = network.reaches, network.nodes
    body = nodes.body.to_numpy()
    selected = np.flatnonzero(hit & (body >= 0))
    if selected.size == 0:
        return {}, []
    flow = reaches.discharge.to_numpy()
    head = sh.get_coordinates(sh.get_point(reaches.geometry.array, 0))
    tail = sh.get_coordinates(sh.get_point(reaches.geometry.array, -1))
    volumes = []
    basins = {}
    offset = river.offsets[-1]
    drift = options.wind * (0.03 if options.floating else 0.0)
    for node in selected:
        body_id = int(body[node])
        basin = network.open_water.iloc[body_id]
        incoming = np.flatnonzero((reaches.v == node) & (flow > MIN_FLOW))
        outgoing = np.flatnonzero((reaches.u == node) & (flow > MIN_FLOW))
        taps = np.r_[
            np.column_stack([tail[incoming], flow[incoming]]), np.column_stack([head[outgoing], -flow[outgoing]])
        ]
        taps[np.abs(taps[:, 2]) <= BASIN_CURRENT_FLOW, 2] = 0
        grid = basin_grid(
            basin.geometry,
            taps,
            sea=basin.sea,
            mean_depth=basin.mean_depth,
            domain=network.territory,
            wind=options.wind,
            coriolis=options.coriolis,
            open_step=options.step,
            mixed_layer=options.mixed_layer,
            max_workers=options.max_workers,
        )
        indices = np.full(grid.wet.shape, -1)
        indices[grid.wet] = offset + np.arange(grid.wet.sum())
        basins[body_id] = BasinCells(grid, offset)
        offset += grid.wet.sum()
        volumes.append(grid.depth[grid.wet] * grid.step**2)
        _grid_sides(sides, grid, indices, drift)
        _river_mouths(sides, river, indices[grid.wet][grid.taps], incoming, outgoing, flow)
    return basins, volumes


def assemble(network, release_reaches, release_bodies, fractions, *, seconds, step, options):
    """Select the downstream domain and assemble cells and transport sides."""
    release_reaches = release_reaches[release_reaches >= 0]
    hit, selected = _downstream(network, release_reaches, release_bodies, fractions, seconds)
    river = _river_cells(network.reaches, selected, step)
    sides = _Sides()
    river_volume = _river_sides(sides, network, river, step)
    basins, basin_volume = _basin_cells(network, river, sides, hit, options)
    return TransportCells(river, basins, np.concatenate([river_volume, *basin_volume]), *sides.arrays())
