"""Elements of the ecological network: cores and the parks that serve homes far from every core."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from objectnat.methods.ecology._grid import cover, opened, patches, within

PRIVATE = 0.04  # share of buildings from which green land belongs to housing and is no core
BUILT_PARK = 0.12  # the same for a node


def massifs(land, water_core, sure, roads, scale, cell: float, max_workers=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Labels and areas, ha, of the cores: wide green land of ``massif_ha`` and more.

    ``water_core`` is wide water that no core crosses; cells of ``sure`` make a core whatever its size.
    """
    wild = land["wild"]
    dense = ndimage.uniform_filter(wild.astype("float32"), size=int(scale.massif_width / 2 / cell)) >= 0.6
    mass = opened(dense & ~water_core & land["inside"], scale.massif_width, cell, max_workers)
    massif, ha = _large_or_sure(mass | sure, sure, scale.massif_ha, cell)
    giant = ha > scale.split_ha
    if giant.any():
        big, rest = np.r_[False, giant][massif], np.r_[False, ~giant][massif]
        calm = _quiet_parts(big, land["built"], roads, scale, cell, max_workers)
        massif, ha = _large_or_sure(rest | calm | (sure & (massif > 0)), sure, scale.massif_ha, cell)
    if ha.size == 0:
        return massif, ha
    # A road or a railway does not make two forests of one: pieces less than half a corridor apart are one core.
    joined, _ = ndimage.label(within(massif > 0, scale.band / 4, cell, max_workers))
    joined = np.where(massif > 0, joined, 0)
    area = np.bincount(joined.ravel())[1:] * cell**2 / 1e4
    order = np.argsort(-area, kind="stable")[: int((area > 0).sum())]
    rank = np.zeros(len(area) + 1, dtype=int)
    rank[order + 1] = np.arange(1, len(order) + 1)
    return rank[joined], area[order]


def _large_or_sure(mask, sure, least_ha: float, cell: float):
    label, ha = patches(mask, 0, cell)
    kept = ha >= least_ha
    kept[np.unique(label[sure & (label > 0)]) - 1] = True
    return np.r_[0, np.cumsum(kept) * kept][label], ha[kept]


def _quiet_parts(big, built, roads, scale, cell: float, max_workers=None) -> np.ndarray:
    """A forest that covers half a region is its ground: only the parts far from roads and settlements stay."""
    noisy = roads | opened(built, 4 * cell, cell, max_workers)
    calm = np.zeros(big.shape, dtype=bool)
    for metres in (1_000, 2_000, 3_000, 5_000):  # as far from the roads as it takes to fall apart
        part, ha = patches(
            opened(big & ~within(noisy, metres, cell, max_workers), scale.massif_width, cell, max_workers),
            scale.calm_ha,
            cell,
        )
        large = np.r_[False, ha > scale.split_ha][part]
        calm |= (part > 0) & ~large
        big = large
        if not large.any():
            break
    return calm | big


def nodes(land, massif, home, floor, grid, scale):
    """
    The largest parks where homes are far from every core.

    Returns labels of all parks, their areas, the labels picked and the homes served by cores alone and by all.
    """
    park = land["public"] & (land["density"] < BUILT_PARK) | (land["density"] < PRIVATE)
    park &= land["wood"] & ~land["garden"] & ~land["yard"] & (massif == 0) & land["inside"]
    node, node_ha = patches(opened(park, scale.node_width, grid.cell), scale.node_ha, grid.cell)

    def near(xy):
        found = np.zeros(len(home), dtype=bool)
        if len(xy):  # only homes around the patch: most patches are small and there are hundreds of them
            low, high = xy.min(axis=0) - scale.node_reach, xy.max(axis=0) + scale.node_reach
            around = ((home >= low) & (home <= high)).all(axis=1)
            found[around] = cKDTree(xy).query(home[around], distance_upper_bound=scale.node_reach)[0] < np.inf
        return found

    reach = near(_edges_of(massif, grid)[0])
    first = reach.copy()
    border, owner = _edges_of(node, grid)
    order = np.argsort(owner, kind="stable")
    cuts = np.searchsorted(owner[order], np.arange(1, len(node_ha) + 2))
    served = {n + 1: near(border[order[a:b]]) for n, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))}
    picked = []
    while served:
        # Homes reached for the first time, with a bonus for size: of two equal parks the larger one leads.
        gain = {n: floor[v & ~reach].sum() for n, v in served.items()}
        gain = {n: v * node_ha[n - 1] ** 0.25 for n, v in gain.items() if v >= scale.node_homes}
        if not gain:
            break
        best = max(gain, key=gain.get)
        reach |= served.pop(best)
        picked.append(best)
    return node, node_ha, picked, first, reach


def _edges_of(label, grid):
    """Border cells of labelled patches: their coordinates and labels."""
    inner = ndimage.minimum_filter(label, size=3) == label
    j, i = np.nonzero((label > 0) & ~inner)
    return np.column_stack([grid.x0 + (i + 0.5) * grid.cell, grid.y0 + (j + 0.5) * grid.cell]), label[j, i]


def protected(reserves, inside, built, grid, scale):
    """Masks of protected land and of the places large enough to be a core whatever their width."""
    mask = cover(reserves.geometry.array, grid)
    if not scale.reserve_ha:
        return mask, np.zeros(mask.shape, dtype=bool)
    return mask, patches(mask & inside & ~built, scale.reserve_ha, grid.cell)[0] > 0
