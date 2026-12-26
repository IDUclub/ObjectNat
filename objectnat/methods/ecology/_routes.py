"""Corridors as cheapest paths over a resistance raster."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import shapely
from iduedu import group_distances_csr
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

from objectnat._rust import directed_paths, straighten_paths  # pylint: disable=no-name-in-module
from objectnat.methods.ecology._grid import within

HOLDS, WEAK = 0.5, 0.2  # share of greenery in the band where a corridor holds and where it is only narrow
SHARED = 0.5  # share of the price that a corridor pays where another one runs already
PAD = 25  # cells around a route in which a straighter one is looked for
LARGEST = 1_500_000  # cells: a longer route keeps its way
FOLLOW = 3.0  # cells: what a turn costs a bank or a river
LINE = 200  # cells: the longest straight line of a corridor
END_DETOUR = 1.5  # the same for a loose end of an axis, which has to lead somewhere
NEIGHBOURS = ((0, 1), (1, 0), (1, 1), (1, -1))
DETOUR = 2.5  # a second route is added where the network makes this many times the direct way


class Moves(NamedTuple):
    """Graph of the passable cells of a raster."""

    graph: csr_matrix
    cells: np.ndarray  # raster cell of every node
    node: np.ndarray  # node of every raster cell, -1 where impassable


def grid_graph(resistance: np.ndarray, cell: float) -> Moves:
    """Moves between the eight neighbours of a cell; a move costs its length times the mean resistance."""
    ny, nx = resistance.shape
    index = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, costs = [], [], []
    for dy, dx in NEIGHBOURS:
        a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
        b = (slice(dy, ny), slice(max(0, dx), nx - max(0, -dx)))
        ok = np.isfinite(resistance[a]) & np.isfinite(resistance[b])
        rows.append(index[a][ok])
        cols.append(index[b][ok])
        costs.append(cell * np.hypot(dx, dy) * (resistance[a][ok] + resistance[b][ok]) / 2)
    i, j, w = map(np.concatenate, (rows, cols, costs))
    cells = np.flatnonzero(np.isfinite(resistance).ravel())
    node = np.full(ny * nx, -1, dtype=np.int64)
    node[cells] = np.arange(len(cells))
    i, j = node[i], node[j]
    return Moves(coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(len(cells),) * 2).tocsr(), cells, node)


def routes(moves: Moves, groups: dict, paths: bool = True) -> pd.DataFrame:
    """Cheapest paths between groups of raster cells; paths come back as raster cells."""
    inside = {}
    for g, cells in groups.items():
        nodes = moves.node[np.asarray(cells, dtype=np.int64)]
        inside[g] = nodes[nodes >= 0]
    found = group_distances_csr(moves.graph, inside, paths=paths)
    if paths:
        found["path"] = [moves.cells[np.asarray(p, dtype=np.int64)] for p in found.path]
    return found


def path_metres(path: np.ndarray, width: int, cell: float) -> float:
    """Length of a route on the eight-neighbour grid."""
    return cell * np.hypot(np.diff(path // width), np.diff(path % width)).sum()


def dry_route(path: np.ndarray, sea: np.ndarray, scale) -> bool:
    """Reject causeways with open water all around them."""
    return sea[path].sum() * scale.routing_cell <= 4 * scale.band


def _network_edges(cells, node, shape, cell, size, first=0):
    """Metre-weighted edges incident to newly occupied cells."""
    height, width = shape
    y, x = np.divmod(cells, width)
    rows, cols, weights = [], [], []
    directions = (*NEIGHBOURS, *((-dy, -dx) for dy, dx in NEIGHBOURS)) if first else NEIGHBOURS
    for dy, dx in directions:
        inside = (y + dy >= 0) & (y + dy < height) & (x + dx >= 0) & (x + dx < width)
        start = node[cells[inside]]
        end = node[cells[inside] + dy * width + dx]
        joined = end >= 0
        if first:
            joined &= (end < first) | (start < end)
        rows.append(start[joined])
        cols.append(end[joined])
        weights.append(np.full(joined.sum(), cell * np.hypot(dy, dx)))
    i, j, w = map(np.concatenate, (rows, cols, weights))
    return csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(size, size))


class LinkNetwork:
    """Occupied cells and their shortest paths in metres."""

    def __init__(self, parks, axes, shape, scale, max_workers=None):
        self.max_workers = max_workers
        self.scale = scale
        self.detour = DETOUR
        self.count = np.zeros(shape, dtype=np.int32)
        self.moves = None
        for path in (*parks, *axes):
            self.count.ravel()[np.unique(path)] += 1

    def add(self, path):
        """Lay only the cells of a corridor that add to the network."""
        occupied = self.count.ravel()
        new = np.unique(path[occupied[path] == 0])
        occupied[new] = 1
        if self.moves is not None and new.size:
            graph, cells, node = self.moves
            first, size = len(cells), len(cells) + len(new)
            node[new] = np.arange(first, size)
            added = _network_edges(new, node, self.count.shape, self.scale.routing_cell, size, first)
            graph.resize((size, size))
            self.moves = Moves(graph + added, np.r_[cells, new], node)

    def distances(self, starts, metres=None):
        """Shortest way round from any start, far enough to test the proposed link."""
        cell, limit = self.scale.routing_cell, self.scale.loop_max
        if self.moves is None:
            cells = np.flatnonzero(self.count)
            node = np.full(self.count.size, -1, dtype=np.int32)
            node[cells] = np.arange(len(cells))
            graph = _network_edges(cells, node, self.count.shape, cell, len(cells))
            self.moves = Moves(graph, cells, node)
        reach = self.detour * (limit if metres is None else metres) + limit / 6
        return dijkstra(self.moves.graph, indices=self.moves.node[starts], min_only=True, limit=reach)

    def dangling(self, end, axis):
        """Whether the only occupied cells near an end belong to its own axis."""
        near, local, _ = _window(self.count, np.array([end]), self.scale.band, self.scale.routing_cell)
        own = np.isin(near.ravel(), axis)
        other = self.count.ravel()[near] > own.reshape(near.shape)
        seed = np.zeros(near.shape, dtype=bool)
        seed.ravel()[local] = True
        return not (other & within(seed, self.scale.band, self.scale.routing_cell, self.max_workers)).any()


def tree_links(pairs: pd.DataFrame, groups: dict, network: LinkNetwork, resistance) -> pd.DataFrame:
    """Lay the cheapest tree over all elements and axes."""
    n, scale = len(groups), network.scale
    cost = coo_matrix((pairs.cost + 1e-6, (pairs.group_a, pairs.group_b)), shape=(n, n)).tocsr()
    tree = minimum_spanning_tree(cost).tocoo()
    chosen = {(min(a, b), max(a, b)) for a, b in zip(tree.row, tree.col)}
    keep = [(min(a, b), max(a, b)) in chosen for a, b in zip(pairs.group_a, pairs.group_b)]
    links = pairs[np.array(keep, dtype=bool)].assign(tree=True).sort_values("cost")
    if not links.empty:
        ends = [[groups[g] for g in links[side]] for side in ("group_a", "group_b")]
        ways = direct_paths(resistance, *ends, list(links.path), scale.turn * scale.band / scale.routing_cell)
        links["path"] = [old if new is None else new for old, new in zip(links.path, ways)]
    for path in links.path:
        network.add(path)
    return links


def loop_links(pairs: pd.DataFrame, links: pd.DataFrame, network: LinkNetwork, resistance, sea) -> pd.DataFrame:
    """Add second routes that save a long way round."""
    scale = network.scale
    loops = []
    laid = pd.MultiIndex.from_frame(links[["group_a", "group_b"]])
    new = ~pd.MultiIndex.from_frame(pairs[["group_a", "group_b"]]).isin(laid)
    candidates = pairs[new & (pairs.metres <= scale.loop_max) & (pairs.through == 0)]
    for row in candidates.sort_values("cost", kind="stable").itertuples():
        if not (0 < scale.loop_max < np.inf) or len(row.path) < 2:
            continue
        way = network.distances(row.path[:1], row.metres)
        if way[network.moves.node[row.path[-1]]] > network.detour * row.metres + scale.loop_max / 6:
            path = _straight_link(row.path, network, resistance, sea, way, row.metres)
            network.add(path)
            loops.append((row.group_a, row.group_b, row.cost, path, False))
    return _append_links(links, loops)


def _append_links(links, extra):
    if not extra:
        return links
    return pd.concat(
        [links, pd.DataFrame(extra, columns=["group_a", "group_b", "cost", "path", "tree"])], ignore_index=True
    )


def _window(grid, starts, reach, cell):
    """Raster cell numbers and a slice around the starting cells."""
    y, x = np.divmod(starts, grid.shape[1])
    pad = int(np.ceil(reach / cell))
    top, left = max(0, y.min() - pad), max(0, x.min() - pad)
    box = (slice(top, y.max() + pad + 1), slice(left, x.max() + pad + 1))
    height, width = grid[box].shape
    cells = np.arange(top, top + height)[:, None] * grid.shape[1] + np.arange(left, left + width)
    return cells, (y - top) * width + x - left, box


def _straight_link(path, network, resistance, sea, way, searched=None, leaves_axis=None):
    """Reduce turns while keeping the same attachment points, length limit and water test."""
    steps = np.diff(path)
    if (steps == steps[0]).all():
        return path
    scale = network.scale
    cell = scale.routing_cell
    cells, local, box = _window(resistance, path, max(PAD, len(path) // 5) * cell, cell)
    ends = local[[0, -1]]
    cost = np.where(network.count[box], np.inf, resistance[box])
    cost.ravel()[ends] = resistance.ravel()[path[[0, -1]]]
    (new,) = direct_paths(cost, [ends[:1]], [ends[-1:]], [local], scale.turn * scale.band / cell)
    if new is not None:
        new = cells.ravel()[new]
        if searched is not None:
            metres = path_metres(new, resistance.shape[1], cell)
            if metres > searched:
                way = network.distances(path[:1], min(metres, scale.loop_max))
        if _saves_way(new, network, way) and dry_route(new, sea, scale) and (leaves_axis is None or leaves_axis(new)):
            return new
    return path


def _shortcut(starts, network, resistance, sea, leaves_axis=None, among=None):
    """Find the cheapest eligible attachment from an axis end or a park, only to cells ``among`` if given."""
    scale = network.scale
    cell, limit = scale.routing_cell, scale.loop_max
    cells, source, box = _window(resistance, starts, limit, cell)
    occupied = network.count[box] > 0
    if among is not None:
        occupied &= among[box]
    seed = np.zeros(cells.shape, dtype=bool)
    seed.ravel()[source] = True
    targets = np.flatnonzero(occupied & ~seed & within(seed, limit, cell, network.max_workers))
    if not targets.size:
        return None
    way = network.distances(starts)
    straight = ndimage.distance_transform_edt(~seed).ravel()[targets] * cell
    targets = targets[way[network.moves.node[cells.ravel()[targets]]] > network.detour * straight + limit / 6]
    if not targets.size:
        return None

    moves = grid_graph(resistance[box], cell)
    targets = targets[moves.node[targets] >= 0]
    if targets.size:
        return _first_shortcut(moves, source, targets, cells, network, sea, way, leaves_axis)
    return None


def _routes_from(moves, source, targets, groups, labels):
    """Route from one group to the cheapest cell in each destination group."""
    # One-way sinks stop the search as soon as it reaches each group and avoid reverse searches.
    graph = moves.graph
    size = len(moves.cells)
    origins = moves.node[targets]
    order = np.argsort(origins)
    origins, groups = origins[order], groups[order]
    valid = origins >= 0
    origins, groups = origins[valid], groups[valid]
    indptr = graph.indptr.copy()
    indptr[1:] += np.cumsum(np.bincount(origins, minlength=size), dtype=indptr.dtype)
    added = indptr[origins + 1] - 1
    old = np.ones(graph.nnz + len(added), dtype=bool)
    old[added] = False
    data = np.zeros(len(old), dtype=graph.data.dtype)
    data[old] = graph.data
    indices = np.empty(len(old), dtype=graph.indices.dtype)
    indices[old], indices[added] = graph.indices, size + groups
    sinks = np.arange(len(labels))
    terminal_graph = csr_matrix(
        (data, indices, np.r_[indptr, np.full(len(sinks), indptr[-1], dtype=indptr.dtype)]),
        shape=(size + len(sinks),) * 2,
    )
    terminal_moves = Moves(
        terminal_graph, np.r_[moves.cells, -np.ones(len(sinks), dtype=int)], np.r_[moves.node, size + sinks]
    )
    terminals = {label: [len(moves.node) + n] for n, label in enumerate(labels)}
    found = routes(terminal_moves, {0: source, **terminals})
    found = found[found.group_a == 0].copy()
    found["path"] = [path[:-1] for path in found.path]
    return found


def _saves_way(path, network, way):
    cell, limit = network.scale.routing_cell, network.scale.loop_max
    metres = path_metres(path, network.count.shape[1], cell)
    return metres <= limit and way[network.moves.node[path[-1]]] > network.detour * metres + limit / 6


def _first_shortcut(moves, source, targets, cells, network, sea, way, leaves_axis):
    def acceptable(path):
        return (
            _saves_way(path, network, way)
            and dry_route(path, sea, network.scale)
            and (leaves_axis is None or leaves_axis(path))
        )

    found = _routes_from(moves, source, targets, np.zeros(len(targets), dtype=int), [1])
    if found.empty:
        return None
    local = found.path.iloc[0]
    path = cells.ravel()[local]
    if acceptable(path):
        return found.cost.iloc[0], path
    targets = targets[targets != local[-1]]
    if not targets.size:
        return None

    groups = np.arange(len(targets))
    found = _routes_from(moves, source, targets, groups, groups + 1)
    for row in found.sort_values("cost", kind="stable").itertuples():
        path = cells.ravel()[row.path]
        if acceptable(path):
            return row.cost, path
    return None


def _lay_shortcut(candidate, starts, network, resistance, sea, label, leaves_axis=None):
    cost, path = candidate
    path = _straight_link(path, network, resistance, sea, network.distances(starts), leaves_axis=leaves_axis)
    network.add(path)
    a, b = label.ravel()[path[[0, -1]]]
    return int(a), int(b), cost, path, False


def _axis_end(axis, end, resistance, scale, max_workers=None):
    """The source cells and a test for routes that leave this axis promptly."""
    width = resistance.shape[1]
    cell = scale.routing_cell
    axis = axis if axis[0] == end else axis[::-1]
    y, x = np.divmod(axis, width)
    metres = np.r_[0, np.cumsum(cell * np.hypot(np.diff(y), np.diff(x)))]
    starts = axis[metres <= min(scale.loop_max / 6, metres[-1] / 3)]
    starts = starts[np.isfinite(resistance.ravel()[starts])]
    cells, local, box = _window(resistance, axis, scale.band / 2, cell)
    on_axis = np.zeros(cells.shape, dtype=bool)
    on_axis.ravel()[local] = True
    near = cells[within(on_axis, scale.band / 2, cell, max_workers)]
    near.sort()

    def leaves_axis(path):
        j, i = np.divmod(path, width)
        inside = (j >= box[0].start) & (j < box[0].stop) & (i >= box[1].start) & (i < box[1].stop)
        positions = np.searchsorted(near, path).clip(max=near.size - 1)
        beside = inside & (near[positions] == path)
        return all(path_metres(path[run], width, cell) <= scale.band for run in runs_of(beside) if beside[run[0]])

    return starts, leaves_axis


def _from_end(starts, network, resistance, sea, leaves_axis, parks):
    """Attachment of an axis end: the line that is cheapest to reach or, if that is shorter, a park."""
    line = _shortcut(starts, network, resistance, sea, leaves_axis)
    # Along the cheapest way an end would follow the next bank: here length counts for more than the ground.
    park = _shortcut(starts, network, np.sqrt(resistance), sea, leaves_axis, parks)
    if line is None or park is None:
        return line or park
    width, cell = resistance.shape[1], network.scale.routing_cell
    return min(line, park, key=lambda found: path_metres(found[1], width, cell))


def end_links(axes, links, network, resistance, sea, label):
    """Join dangling ends in increasing cost order, testing again after every addition."""
    if network.scale.loop_max <= 0 or not np.isfinite(network.scale.loop_max):
        return links
    extra, parks = [], (label >= 0).reshape(resistance.shape)
    network.detour = END_DETOUR
    ends = {
        n: (end, axis)
        for n, (end, axis) in enumerate(
            (end, axis) for axis in axes for end in np.unique(axis[[0, -1]]) if axis[0] != axis[-1]
        )
        if np.isfinite(resistance.ravel()[end]) and network.dangling(end, axis)
    }
    sources = {
        n: _axis_end(axis, end, resistance, network.scale, network.max_workers) for n, (end, axis) in ends.items()
    }
    cached = {}
    while ends:
        for n in ends.keys() - cached.keys():
            starts, leaves_axis = sources[n]
            cached[n] = _from_end(starts, network, resistance, sea, leaves_axis, parks)
        best = min((n for n in ends if cached[n] is not None), key=lambda n: cached[n][0], default=None)
        if best is None:
            break
        candidate = cached[best]
        path = candidate[1]
        cell, limit = network.scale.routing_cell, network.scale.loop_max
        starts, leaves_axis = sources[best]
        way = network.distances(starts)
        if not _saves_way(path, network, way):
            del cached[best]
            continue
        extra.append(_lay_shortcut(candidate, starts, network, resistance, sea, label, leaves_axis))
        del ends[best]
        del cached[best]
        y, x = np.divmod(extra[-1][3], resistance.shape[1])
        # New cells can offer a cheaper destination only to ends in reach; old destinations are rechecked on use.
        for n, (end, axis) in list(ends.items()):
            j, i = divmod(end, resistance.shape[1])
            if ((y - j) ** 2 + (x - i) ** 2).min() * cell**2 <= max(limit * 7 / 6, network.scale.band) ** 2:
                del cached[n]
                if not network.dangling(end, axis):
                    del ends[n]
    network.detour = DETOUR
    return _append_links(links, extra)


def park_links(parks, links, network, resistance, sea, label):
    """Add alternate routes for parks that have fewer than two attachments."""
    if network.scale.loop_max <= 0 or not np.isfinite(network.scale.loop_max):
        return links
    degree = np.zeros(len(parks), dtype=int)
    for a, b in zip(links.group_a, links.group_b):
        if 0 <= a < len(parks):
            degree[a] += 1
        if 0 <= b < len(parks) and b != a:
            degree[b] += 1
    extra = []
    for n in np.flatnonzero(degree < 2).tolist():
        starts = parks[n]
        while degree[n] < 3:
            candidate = _shortcut(starts, network, resistance, sea)
            if candidate is None:
                break
            _, b, *rest = _lay_shortcut(candidate, starts, network, resistance, sea, label)
            extra.append((n, b, *rest))
            degree[n] += 1
            if 0 <= b < len(parks) and b != n:
                degree[b] += 1
    return _append_links(links, extra)


def cross_links(graph: Moves, network: np.ndarray, homes: np.ndarray, scale, max_workers=None) -> list[np.ndarray]:
    """Links through dense housing the network leaves aside: from the heaviest far place to both sides of it."""
    found, network, cell = [], network.copy(), scale.routing_cell
    width = network.shape[1]
    window = int(2 * scale.cross_reach / cell)
    for _ in range(8):
        far = np.where(within(network, scale.cross_reach, cell, max_workers), 0, homes)
        around = ndimage.uniform_filter(far, size=window) * window**2
        around = np.where(far > 0, around, 0)
        heart = int(np.argmax(around))
        if around.ravel()[heart] < scale.cross_homes:
            break
        j, i = np.nonzero(network)
        angle = np.floor(np.degrees(np.arctan2(j - heart // width, i - heart % width)) % 360 / 30).astype(int)
        cells = j * width + i
        angles, groups = np.unique(angle, return_inverse=True)
        ways = _routes_from(graph, [heart], cells, groups, angles + 1)
        rays = [(c, b - 1, np.asarray(p, dtype=np.int64)) for b, c, p in zip(ways.group_b, ways.cost, ways.path)]
        # the two arms leave in opposite directions, within 60 degrees
        pairs = [
            (a[0] + b[0], a[2], b[2]) for n, a in enumerate(rays) for b in rays[:n] if 4 <= (a[1] - b[1]) % 12 <= 8
        ]
        if not pairs:
            break
        _, one, two = min(pairs, key=lambda item: item[0])
        shared = min(len(one), len(two))
        shared = int(np.argmin(np.r_[one[:shared] == two[:shared], False]))  # both arms may start with one spur
        path = np.r_[one[shared - 1 :][::-1], two[shared:]]
        network.ravel()[path] = True
        found.append(path)
    return found


def sections(path: np.ndarray, share: np.ndarray, scale) -> list[tuple[int, int, int]]:
    """Runs ``(state, start, end)`` along a path: 0 holds, 1 weak, 2 broken; short runs are smoothed away."""
    cell = scale.routing_cell
    state = np.select([share[path] >= HOLDS, share[path] >= WEAK], [0, 1], 2)
    state = ndimage.median_filter(state, size=min(2 * int(scale.band / cell / 2) + 1, len(state)), mode="nearest")
    while True:
        cuts = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
        runs = np.diff(cuts)
        n = int(np.argmin(runs))
        if len(runs) == 1 or runs[n] * cell >= (scale.band if scale.along_streets else scale.band / 2):
            break
        # the shortest run takes the state of its longer neighbour
        left, right = (runs[n - 1] if n else 0), (runs[n + 1] if n + 1 < len(runs) else 0)
        state[cuts[n] : cuts[n + 1]] = state[cuts[n] - 1] if left >= right else state[cuts[n + 1]]
    return [(int(state[a]), a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def refine(lines, resistance: np.ndarray, band: float, grid, turn: float) -> list[np.ndarray]:
    """The corridors of the level above, each routed anew inside its own band on this level's cells."""
    height, width = resistance.shape
    paths = []
    for line in lines:
        xy = shapely.get_coordinates(shapely.segmentize(line, grid.cell / 2))
        i, j = np.floor((xy - (grid.x0, grid.y0)) / grid.cell).astype(int).T
        ok = (i >= 0) & (i < width) & (j >= 0) & (j < height)
        i, j = i[ok], j[ok]
        if len(i) < 2:
            continue
        pad = int(np.ceil(band / 2 / grid.cell)) + 1
        top, left = max(j.min() - pad, 0), max(i.min() - pad, 0)
        window = resistance[top : j.max() + pad + 1, left : i.max() + pad + 1]
        on = np.zeros(window.shape, dtype=bool)
        on[j - top, i - left] = True
        window = np.where(within(on, band / 2, grid.cell, grid.max_workers), window, np.inf)
        free = np.isfinite(window[j - top, i - left])
        if free.sum() < 2:
            continue
        cells = ((j - top) * window.shape[1] + i - left)[free]
        runs = [cells]
        if cells[0] == cells[-1]:
            # Merging all states of a parent link can recover a closed ring.
            middle = len(cells) // 2
            runs = [cells[: middle + 1], cells[middle:]]
        runs = [run for run in runs if run[0] != run[-1]]
        for path in direct_paths(window, [run[:1] for run in runs], [run[-1:] for run in runs], runs, turn):
            if path is None:  # no way between the ends inside the band
                continue
            paths.append((path // window.shape[1] + top) * width + path % window.shape[1] + left)
    return paths


def runs_of(values: np.ndarray) -> list[np.ndarray]:
    """Positions of an array split where its value changes."""
    return np.split(np.arange(len(values)), np.flatnonzero(np.diff(values)) + 1)


def direct_paths(cost: np.ndarray, starts, ends, around, turn: float) -> list[np.ndarray | None]:
    """
    Routes between sets of cells with few turns, near the routes ``around``; ``None`` where there is no way.

    ``turn`` is the price of a turn by 90 degrees, in cells times resistance. Routes are laid one after another and
    join those laid before.
    """
    ny, nx = cost.shape
    windows, near = [], [np.divmod(np.asarray(path), nx) for path in around]
    for (j, i), path in zip(near, around):
        pad = max(PAD, len(path) // 5)
        windows.append(
            (max(i.min() - pad, 0), max(j.min() - pad, 0), min(i.max() + pad + 1, nx), min(j.max() + pad + 1, ny))
        )
    windows = np.array(windows, dtype=np.int64).reshape(-1, 4)
    small = (windows[:, 2] - windows[:, 0]) * (windows[:, 3] - windows[:, 1]) <= LARGEST
    index = np.flatnonzero(small)
    sets = [[np.asarray(group[n], dtype=np.int64) for n in index] for group in (starts, ends)]
    found = directed_paths(cost.astype(np.float32), *sets, windows[index], turn, SHARED)
    result = [None if fits else np.asarray(path, dtype=np.int64) for fits, path in zip(small, around)]
    for n, path in zip(index, found):
        result[n] = path
    return result


def straight_paths(
    paths: list[np.ndarray], follow: list[bool], cost: np.ndarray, turn: float, bend: float, max_workers=None
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Paths of cells redrawn with few turns, each turn rounded within ``bend`` cells of its corner.

    Returns for every path the cells under it, the points of the line in cells of the raster and the point of
    each cell.

    Paths are cut where they meet or part, and a stretch shared by several is straightened once, so that they stay
    together. ``turn`` is the cost that is worth one turn less, in cells times resistance. Paths marked in
    ``follow`` keep to their cells whatever the cost: banks and rivers.
    """
    if not paths:
        return []
    width, size = cost.shape[1], cost.size
    steps = np.concatenate([np.minimum(p[1:], p[:-1]) * size + np.maximum(p[1:], p[:-1]) for p in paths])
    steps = np.unique(steps)
    meeting = np.bincount(np.r_[steps // size, steps % size], minlength=size) != 2
    for path in paths:
        meeting[path[[0, -1]]] = True
    pieces, order, strict = {}, [], {}
    for path, keep in zip(paths, follow):
        cuts = np.flatnonzero(meeting[path])
        # a loop that comes back to its cell has no straight line: it is cut in the middle
        loops = [(i + j) // 2 for i, j in zip(cuts[:-1], cuts[1:]) if path[i] == path[j]]
        cuts = np.union1d(cuts, loops).astype(int)
        own = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            piece = path[a : b + 1]
            back = (piece[0], piece[1]) > (piece[-1], piece[-2])
            piece = piece[::-1] if back else piece
            n = pieces.setdefault(piece.tobytes(), (len(pieces), piece))[0]
            strict[n] = strict.get(n, False) or keep
            own.append((n, back))
        order.append(own)
    cells = [piece for _, piece in pieces.values()]
    kept = [None] * len(cells)
    for keep in (False, True):
        chosen = [n for n in range(len(cells)) if strict[n] == keep]
        if not chosen:
            continue
        if keep:
            on = np.zeros(cost.shape, dtype=bool)
            on.ravel()[np.concatenate([cells[n] for n in chosen])] = True
            ground, price = np.where(within(on, 1, 1, max_workers), 1.0, 100.0), FOLLOW
        else:
            ground, price = np.where(np.isfinite(cost), cost, 1e6), turn / 3
        flat = np.concatenate([cells[n] for n in chosen]).astype(np.int64)
        offsets = np.r_[0, np.cumsum([len(cells[n]) for n in chosen])].astype(np.int64)
        mask = straighten_paths(ground.astype(np.float32), flat, offsets, price, LINE, n_threads=max_workers)
        for n, a, b in zip(chosen, offsets[:-1], offsets[1:]):
            kept[n] = mask[a:b]
    drawn = [_rounded(piece[mask], width, bend) for piece, mask in zip(cells, kept)]
    found = []
    for own in order:
        points = [drawn[n][::-1] if back else drawn[n] for n, back in own]
        points = np.concatenate([points[0]] + [part[1:] for part in points[1:]])
        # one point for every cell of the way
        way = np.r_[0, np.cumsum(np.abs(np.diff(points, axis=0)).max(axis=1))]
        at = np.searchsorted(way, np.arange(int(np.ceil(way[-1])) + 1)).clip(max=len(points) - 1)
        at[-1] = len(points) - 1
        column, line = np.round(points[at]).astype(np.int64).T
        found.append((line * width + column, points, at))
    return found


def _rounded(vertices: np.ndarray, width: int, bend: float) -> np.ndarray:
    """Points of a polyline between cells, at most half a cell apart, with its corners rounded."""
    xy = np.column_stack([vertices % width, vertices // width]).astype(float)
    if len(xy) > 2:
        length = np.hypot(*np.diff(xy, axis=0).T)
        parts, t = [xy[:1]], np.linspace(0, 1, 13)[:, None]
        for n in range(1, len(xy) - 1):
            reach = min(bend, length[n - 1] / 2, length[n] / 2)
            start = xy[n] + (xy[n - 1] - xy[n]) * reach / length[n - 1]
            end = xy[n] + (xy[n + 1] - xy[n]) * reach / length[n]
            parts.append((1 - t) ** 2 * start + 2 * t * (1 - t) * xy[n] + t**2 * end)
        xy = np.concatenate([*parts, xy[-1:]])
    return shapely.get_coordinates(shapely.segmentize(shapely.LineString(xy), 0.5))
