"""Build waterway reaches from their mapped vertices."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree


def inside_of(points, polygons, distance=0.0):
    """Return pairs of point and polygon indices, including the polygon boundary."""
    kwargs = {"predicate": "dwithin", "distance": distance} if distance else {"predicate": "intersects"}
    polygons_found, points_found = sh.STRtree(points).query(polygons, **kwargs)
    return points_found, polygons_found


def _components(edges, body, body_count):
    node = np.where(body >= 0, len(body) + body, np.arange(len(body)))
    count = len(body) + body_count
    graph = coo_matrix((np.ones(len(edges)), (node[edges.u], node[edges.v])), (count, count))
    return csgraph.connected_components(graph, directed=False)[1][node]


def _degrees(edges, size):
    return np.bincount(edges.u, minlength=size), np.bincount(edges.v, minlength=size)


def _segments(lines, step):
    coords, way = sh.get_coordinates(sh.segmentize(lines, step), return_index=True)
    vertices, inverse = np.unique(coords.round(2), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    valid = (way[1:] == way[:-1]) & (inverse[1:] != inverse[:-1])
    u, v = inverse[:-1][valid], inverse[1:][valid]
    key = np.minimum(u, v) * len(vertices) + np.maximum(u, v)
    _, first = np.unique(key, return_index=True)
    return vertices, pd.DataFrame({"u": u[first], "v": v[first], "way": way[:-1][valid][first], "kind": 0})


def _small_lake_links(edges, points, body, small, labels):
    """Connect separate waterway components in the same small lake."""
    out, incoming = _degrees(edges, len(points))
    ends = np.flatnonzero((out + incoming == 1) & (body < 0))
    point_id, polygon_id = inside_of(points[ends], small, 10.0)
    candidates = pd.DataFrame({"end": ends[point_id], "polygon": polygon_id})
    candidates["label"] = labels[candidates.end]

    used = np.unique(edges[["u", "v"]])
    used = used[body[used] < 0]
    lakes = candidates.polygon.unique()
    point_id, polygon_id = inside_of(points[used], small[lakes])
    inside = pd.DataFrame({"polygon": lakes[polygon_id], "node": used[point_id]})
    inside["label"] = labels[inside.node]
    by_lake = dict(tuple(inside.groupby("polygon")))

    links = {}
    for lake, group in candidates.groupby("polygon"):
        group = group.drop_duplicates("label")
        others = by_lake.get(lake, inside.iloc[:0])
        rest = others[~others.label.isin(group.label)].drop_duplicates("label")
        targets = [*group.end, *rest.node]
        if len(targets) < 2:
            continue
        exits = [node for node in targets if out[node] > 0]
        hub = exits[0] if len(exits) == 1 else (targets[-1] if len(rest) else (exits or targets)[0])
        for node in targets:
            if node != hub:
                links[node, hub] = (node, hub) if out[node] == 0 or len(exits) <= 1 else (hub, node)
    return _links(links.values(), 1)


def _links(pairs, kind):
    return pd.DataFrame(list(pairs), columns=["u", "v"], dtype=int).assign(way=-1, kind=kind)


def _snap_mouths(ends, points, body, bodies, water, snap):
    near = sh.STRtree(bodies)
    point_id, basin_id = near.query_nearest(points[ends], max_distance=snap * 3, all_matches=False)
    body[ends[point_id]] = basin_id
    rest = np.setdiff1d(ends, ends[point_id])
    point_id, _ = inside_of(points[rest], water[sh.area(water) > 1e6], 20.0)
    rest = rest[np.unique(point_id)]
    point_id, basin_id = near.query_nearest(points[rest], max_distance=1500.0, all_matches=False)
    body[rest[point_id]] = basin_id
    return ends[body[ends] < 0]


def _gap_links(edges, vertices, ends, labels, snap):
    used = np.unique(edges[["u", "v"]])
    distance, near = cKDTree(vertices[used]).query(vertices[ends], k=12, distance_upper_bound=snap * 2)
    candidates = (distance < np.inf) & (np.r_[labels[used], -1][near] != labels[ends, None])
    has_link = candidates.any(axis=1)
    nearest = near[np.flatnonzero(has_link), candidates.argmax(axis=1)[has_link]]
    return _links(zip(ends[has_link], used[nearest]), 2)


def _chain_order(edges, body):
    """Find and order runs of edges with one predecessor and one successor."""
    out, incoming = _degrees(edges, len(body))
    u, v, kind = (edges[key].to_numpy() for key in ("u", "v", "kind"))
    mid = (incoming == 1) & (out == 1) & (body < 0)
    edge_into = np.full(len(body), -1)
    edge_into[v] = np.arange(len(edges))
    following = np.flatnonzero(mid[u])
    preceding = edge_into[u[following]]
    same = kind[preceding] == kind[following]
    preceding, following = preceding[same], following[same]
    graph = coo_matrix((np.ones(len(preceding)), (preceding, following)), (len(edges), len(edges)))
    chain = csgraph.connected_components(graph, directed=False)[1]

    previous = np.full(len(edges), -1)
    previous[following] = preceding
    position = (previous >= 0).astype(int)
    while (has_previous := previous >= 0).any():
        position[has_previous] += position[previous[has_previous]]
        previous[has_previous] = previous[previous[has_previous]]
        if position.max() > len(edges):
            # Keep individual geometries in directed rings, which have no chain head.
            loop = np.unique(chain[has_previous])
            in_loop = np.isin(chain, loop)
            chain[in_loop] = len(edges) + np.flatnonzero(in_loop)
            break
    return chain, np.lexsort((position, chain))


def _reaches(edges, body, vertices, lines):
    chain, order = _chain_order(edges, body)
    labels = chain[order]
    u, v, way, kind = (edges[key].to_numpy()[order] for key in ("u", "v", "way", "kind"))
    first = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]]) if len(edges) else np.empty(0, int)
    last = np.r_[first[1:], len(edges)] - 1 if len(first) else first
    group = np.repeat(np.arange(len(first)), last - first + 1)
    coords = np.concatenate([vertices[u], vertices[v[last]]])
    coord_order = np.argsort(np.r_[np.arange(len(u)) * 2, last * 2 + 1])
    geometry = sh.linestrings(coords[coord_order], indices=np.r_[group, np.arange(len(first))][coord_order])
    node = np.where(body >= 0, len(body) + body, np.arange(len(body)))
    reaches = gpd.GeoDataFrame(
        {"u": node[u[first]], "v": node[v[last]], "kind": np.array(["mapped", "lake", "gap"])[kind[first]]},
        geometry=geometry,
        crs=lines.crs,
    )
    if "name" in lines:
        names = np.append(lines["name"].to_numpy(dtype=object), None)[way]
        reaches["name"] = _commonest(names, group, len(first))
    widths = np.append(lines["_width"].to_numpy(), np.nan)[way]
    reaches["tag_width"] = pd.Series(widths).groupby(group).median().to_numpy()
    reaches["length_meter"] = sh.length(geometry)
    return reaches[reaches.u != reaches.v].reset_index(drop=True)


def _commonest(names, group, count):
    """The most frequent name of every group, ``None`` where nothing is named."""
    codes, unique = pd.factorize(pd.Series(names, dtype=object), sort=True)
    named = codes >= 0
    pairs, size = np.unique(np.column_stack([group[named], codes[named]]), axis=0, return_counts=True)
    pairs = pairs[np.lexsort((-size, pairs[:, 0]))]
    owner, first = np.unique(pairs[:, 0], return_index=True)
    result = np.full(count, None, dtype=object)
    result[owner] = np.asarray(unique, dtype=object)[pairs[first, 1]]
    return result


def build_graph(lines, water, bodies, border, *, step, snap):
    """Connect vertices, fill small gaps, and collapse open water to one node per body."""
    vertices, edges = _segments(lines.geometry.to_numpy(), step)
    points = sh.points(vertices)
    body = np.full(len(vertices), -1)
    point_id, basin_id = inside_of(points, bodies.geometry.array)
    body[point_id] = basin_id
    edges = edges[(body[edges.u] < 0) | (body[edges.v] < 0)].reset_index(drop=True)

    labels = _components(edges, body, len(bodies))
    small = water[sh.area(water) < 5e7]
    edges = pd.concat([edges, _small_lake_links(edges, points, body, small, labels)], ignore_index=True)
    labels = _components(edges, body, len(bodies))
    out, incoming = _degrees(edges, len(body))
    ends = np.flatnonzero((out == 0) & (incoming > 0) & (body < 0))
    if len(bodies):
        ends = _snap_mouths(ends, points, body, bodies.geometry.array, water, snap)
    if border is not None:
        ends = ends[~sh.covers(border, points[ends])]
    edges = pd.concat([edges, _gap_links(edges, vertices, ends, labels, snap)], ignore_index=True)
    reaches = _reaches(edges, body, vertices, lines)

    ids, indices = np.unique(np.r_[reaches.u, reaches.v, len(body) + np.arange(len(bodies))], return_inverse=True)
    reaches["u"], reaches["v"] = indices[: len(reaches)], indices[len(reaches) : 2 * len(reaches)]
    is_body = ids >= len(body)
    basin = np.where(is_body, ids - len(body), -1)
    geometry = np.concatenate([points, sh.point_on_surface(bodies.geometry.array)])[ids]
    nodes = gpd.GeoDataFrame(
        {"body": basin, "sea": np.r_[bodies.sea, False][basin]},
        geometry=geometry,
        crs=lines.crs,
    )
    return nodes, reaches
