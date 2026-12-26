"""Water as axes of the network: the banks of wide water and the course of narrower rivers and canals."""

import numpy as np
import shapely
from scipy import ndimage

from objectnat.methods.ecology._grid import EIGHT, opened, patches, within
from objectnat.methods.ecology._routes import grid_graph, path_metres, routes, runs_of


def bank_axes(water: np.ndarray, land: np.ndarray, built: np.ndarray, scale, max_workers=None) -> list[np.ndarray]:
    """The banks of the main water from end to end, one per side, as routing cells."""
    cell = scale.routing_cell
    big = opened(water, scale.river_width, cell, max_workers) & water
    label, ha = patches(big, scale.axis_ha, cell)
    if ha.size == 0:
        return []
    # Built-up islands belong to the city across their narrow channels; wild ones in the floodplain do not.
    dry, _ = ndimage.label(land & ~water, structure=EIGHT)
    lived = np.bincount(dry.ravel(), built.ravel()) >= 0.02 * np.bincount(dry.ravel())
    lived[0] = False
    lived = lived[dry]
    channel = water & within(lived, scale.river_width / 2, cell, max_workers)
    ground, ground_ha = patches((lived | channel) & ~big, 0, cell)
    shore = within(label > 0, scale.bank, cell, max_workers)
    axes = []
    for side in range(1, int((ground_ha >= scale.side_ha).sum()) + 1):
        bank = (ground == side) & shore
        # Harbour basins are crossed, not walked around: water beside the bank is open, at three times the cost.
        beside = big & within(bank, scale.band, cell, max_workers)
        strip, _ = patches(bank | beside, 0, cell)
        bank &= strip == 1
        cells = np.flatnonzero(bank.ravel())
        if len(cells) < 2:
            continue
        graph = grid_graph(np.where(bank, 1.0, np.where(beside & (strip == 1), 3.0, np.inf)), cell)
        # The two ends are the farthest pair of bank cells: search from any cell, then from the farthest one.
        first = start = cells[0]
        for _ in range(2):
            ends = cells[:: max(len(cells) // 400, 1)]
            ends = ends[ends != start]
            far = routes(graph, {0: [start], **{n + 1: [c] for n, c in enumerate(ends)}}, paths=False)
            far = far[far.group_a == 0]
            end = ends[int(far.group_b[far.cost.idxmax()]) - 1]
            first, start = start, end
        axis = routes(graph, {0: [first], 1: [start]}).path[0]
        axes.append(axis)
        # The shore of an island is a ring: its other half is an axis too.
        used, skip = np.zeros(bank.shape, dtype=bool), int(2 * (scale.bank + scale.band) / cell) + 1
        used.ravel()[axis[skip:-skip]] = True
        if used.any():
            free = strip == 1
            free &= ~within(used, scale.bank + scale.band, cell, max_workers)
            free.ravel()[[first, start]] = True
            graph = grid_graph(np.where(free, np.where(bank, 1.0, 3.0), np.inf), cell)
            axes += list(routes(graph, {0: [first], 1: [start]}).path[:1])
    return axes


def river_axes(rivers, area, water: np.ndarray, grid, scale) -> list[np.ndarray]:
    """Rivers and canals too narrow for banks of their own: the line of the water, as routing cells."""
    if scale.canal:
        least = shortest = scale.canal
    else:  # its course tells a river that shapes the city from a stream
        least, shortest = scale.rivers, scale.rivers / 4
    big = opened(water, scale.river_width, grid.cell)
    width = water.shape[1]
    axes = []
    around = area.buffer(scale.bank)
    shapely.prepare(around)
    for name, group in rivers.groupby("name"):
        if name == "" or group.length.sum() < least:
            continue
        line = shapely.intersection(shapely.union_all(group.geometry.array), around)
        if line.length < least:
            continue
        if not scale.canal:  # namesakes are different rivers: the length counts along one watercourse
            line = _long_courses(line, least, scale.band)
        line = shapely.line_merge(line) if line.geom_type == "MultiLineString" else line
        for part in shapely.get_parts(line):
            xy = shapely.get_coordinates(shapely.segmentize(part, grid.cell / 2))
            i, j = ((xy - (grid.x0, grid.y0)) // grid.cell).astype(int).T
            ok = (i >= 0) & (i < width) & (j >= 0) & (j < water.shape[0])
            ok[ok] &= ~big[j[ok], i[ok]]
            # Where the line runs through wide water it is cut: each stretch outside is an axis of its own.
            for run in runs_of(ok):
                cells = (j * width + i)[run]
                cells = cells[np.r_[True, np.diff(cells) != 0]]
                if len(run) and ok[run[0]] and len(cells) * grid.cell >= shortest:
                    axes.append(cells)
    return (
        axes
        if scale.canal
        else _without_side_channels(axes, water.shape, shortest, grid.cell, scale.band, grid.max_workers)
    )


def _long_courses(line, least: float, band: float):
    """The parts of a line that lie on watercourses at least ``least`` long, small gaps allowed."""
    parts = shapely.get_parts(line)
    beds = shapely.get_parts(shapely.union_all(shapely.buffer(parts, band)))
    part, bed = shapely.STRtree(beds).query(parts, predicate="within")
    length = np.bincount(bed, shapely.length(parts)[part], minlength=len(beds))
    return shapely.union_all(parts[part[length[bed] >= least]])


def _without_side_channels(axes, shape, shortest: float, cell: float, band: float, max_workers) -> list[np.ndarray]:
    """Arms and side channels of one valley are one axis: a shorter line beside a longer one is dropped."""
    kept, taken = [], np.zeros(shape, dtype=bool)
    for cells in sorted(axes, key=len, reverse=True):
        free = ~within(taken, band / 2, cell, max_workers).ravel()[cells]
        for run in runs_of(free):
            if free[run[0]] and len(run) * cell >= shortest:
                kept.append(cells[run])
                taken.ravel()[cells[run]] = True
    return kept


def open_banks(axes, closed: np.ndarray, scale) -> list[np.ndarray]:
    """The stretches of the axes outside industry; short stretches inside it are walked past."""
    cell, found = scale.routing_cell, []
    for axis in axes:
        shut = closed[axis]
        for run in runs_of(shut):
            if shut[run[0]] and len(run) * cell <= scale.industry_run:
                shut[run] = False
        found += [axis[run] for run in runs_of(shut) if not shut[run[0]] and len(run) * cell >= scale.band]
    return found


def join_water_axes(axes, channel, closed, scale):
    """Continue facing banks and river courses through short gaps at water junctions."""
    height, width = channel.shape
    cell, reach = scale.routing_cell, 2 * scale.band
    tips = []
    for n, axis in enumerate(axes):
        if axis[0] == axis[-1]:
            continue
        for reverse in (False, True):
            path = axis[::-1] if reverse else axis
            y, x = np.divmod(path, width)
            length = np.r_[0, np.cumsum(cell * np.hypot(np.diff(y), np.diff(x)))]
            k = min(np.searchsorted(length, scale.band / 2), len(path) - 1)
            tip = np.array([y[0], x[0]])
            direction = tip - [y[k], x[k]]
            norm = np.linalg.norm(direction)
            if norm:
                tips.append((n, reverse, tip, direction / norm))
    counts = np.bincount(np.concatenate([np.unique(axis) for axis in axes]), minlength=channel.size) if tips else []
    candidates = []
    for i, (a, _, p, d) in enumerate(tips):
        if counts[p[0] * width + p[1]] > 1:
            continue
        for j, (b, _, q, e) in enumerate(tips[:i]):
            delta = q - p
            distance = np.linalg.norm(delta)
            if a != b and 0 < distance * cell < reach and d @ delta > 0.45 * distance and e @ delta < -0.45 * distance:
                if counts[q[0] * width + q[1]] == 1:
                    candidates.append((distance, i, j))
    used = set()
    axes = list(axes)
    for _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        a, reverse, p, _ = tips[i]
        _, _, q, _ = tips[j]
        pad = int(np.ceil(reach / cell))
        top, left = np.maximum(0, np.minimum(p, q) - pad)
        bottom, right = np.minimum((height, width), np.maximum(p, q) + pad + 1)
        box = (slice(top, bottom), slice(left, right))
        bridge = _water_join(
            channel[box], None if closed is None else closed[box], p - (top, left), q - (top, left), scale
        )
        if bridge is None:
            continue
        dy, dx = np.divmod(bridge, right - left)
        path = (dy + top) * width + dx + left
        axes[a] = np.r_[axes[a], path[1:]] if reverse else np.r_[path[:0:-1], axes[a]]
        used.update((i, j))
    return axes


def _water_join(channel, closed, p, q, scale):
    width = channel.shape[1]
    cell = scale.routing_cell
    starts, ends = p[0] * width + p[1], q[0] * width + q[1]
    cost = np.where(channel, 1.0, np.inf)
    cost.ravel()[[starts, ends]] = 1
    found = routes(grid_graph(cost, cell), {0: [starts], 1: [ends]})
    if found.empty:
        return None
    path = found.path.iloc[0]
    if path_metres(path, width, cell) >= 2 * scale.band:
        return None
    if closed is not None:
        shut = closed.ravel()[path]
        if any(
            path_metres(path[run], width, cell) + cell > scale.industry_run for run in runs_of(shut) if shut[run[0]]
        ):
            return None
    return path
