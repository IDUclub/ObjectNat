from typing import Any, Iterable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from iduedu import UrbanGraph, multi_source_dijkstra

from objectnat.methods.accessibility._utils import snap_nodes, timetable_kwargs
from objectnat.methods.accessibility.opportunities import _open_mask, _walkable_nodes
from objectnat.methods.utils.inputs import check_positive, is_metric, read_layer


def get_everyday_needs(
    urban_graph: UrbanGraph,
    *,
    origins: gpd.GeoDataFrame | gpd.GeoSeries,
    places: gpd.GeoDataFrame,
    category_column: str = "category",
    needs: Iterable[str] | None = None,
    limits: float | Iterable[float] = (10, 15),
    weight_type: Literal["time_min", "length_meter"] = "time_min",
    entrance_distance: float = 30.0,
    arrival_time: Any = None,
    stat: Literal["mean", "median", "min", "max"] | float | None = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    opens_column: str | None = None,
    closes_column: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Everyday needs met near every building: how many of them are within a short walk, which ones are missing and how
    long it takes to have the full set, the idea behind the 15-minute city.

    A need is a category of places: groceries, a school, a pharmacy, a park, a stop. For every object of ``origins``
    the function finds the cost of the trip to the nearest place of each category. It says whether something is
    there at all, not whether there is room for everyone: for places in schools or clinics see
    :func:`get_service_provision`.

    Args:
        urban_graph (UrbanGraph):
            IduEdu graph to search on: a walking graph, or an intermodal one to count trips by public transport too.
        origins (GeoDataFrame or GeoSeries):
            Buildings or other objects to describe. Each is attached to its nearest graph node; on walk and
            intermodal graphs only nodes of walkable edges are used.
        places (GeoDataFrame):
            Places of all categories, points or polygons. Rows without a category are left out.
        category_column (str, optional):
            Column of ``places`` with the need a place meets. Defaults to ``"category"``.
        needs (Iterable[str], optional):
            Categories that make up the full set. Defaults to all categories of ``places``. A category without a
            single place counts as missing everywhere.
        limits (float | Iterable[float], optional):
            Costs within which a need counts as met, in units of ``weight_type``. Defaults to 10 and 15 minutes.
        weight_type (Literal["time_min", "length_meter"], optional):
            Cost of the edges: travel time in minutes (default) or length in metres.
        entrance_distance (float, optional):
            A polygon (a park, a campus) can be entered from every graph node this close to it, in metres, and always
            from the nearest one. Defaults to 30.
        arrival_time, stat, max_transfers, min_transfer_min:
            Arrival at the places on a graph with a timetable, as in :func:`get_cumulative_opportunities`.
        opens_column, closes_column (str, optional):
            Opening hours of the places, as in :func:`get_cumulative_opportunities`.

    Returns:
        gpd.GeoDataFrame:
            A copy of ``origins`` with

            - ``to_<need>`` for every need: cost of the trip to the nearest place, NaN when there is no way to any;
            - ``needs_within_<limit>`` for every limit: number of needs met;
            - ``to_all_needs``: cost at which the full set is complete, that is the largest of ``to_<need>``; NaN when
              some need cannot be met;
            - ``last_need``: the need that completes the set, or one that cannot be met;
            - ``missing``: needs not met within the smallest limit, separated by commas; empty when all are met.

            ``attrs["needs"]`` lists the needs.

    Notes:
        - There is one search per need, so the time does not depend on the number of buildings.
        - The way from the building to its graph node is not included; it is usually less than a minute.
        - The result is only as complete as the places: a shop missing from the data looks like a missing need.

    Examples:
        >>> from objectnat import get_everyday_needs, load_example
        >>> result = get_everyday_needs(
        ...     load_example("graph"), origins=load_example("buildings"), places=load_example("places")
        ... )
        >>> no_school = result[result["to_education"] > 15]
    """
    limits = sorted(float(limit) for limit in np.atleast_1d(limits))
    if not limits:
        raise ValueError("limits are empty")
    check_positive(limits=limits[0])
    origins = read_layer(origins, "origins")
    places = read_layer(places, "places")
    for column in (category_column, opens_column, closes_column):
        if column is not None and column not in places:
            raise ValueError(f"places have no column {column!r}")
    places = places[places[category_column].notna()]
    names = sorted(places[category_column].unique()) if needs is None else list(dict.fromkeys(needs))
    if not names:
        raise ValueError("no needs: places have no categories")

    places = places.loc[_open_mask(places, opens_column, closes_column, arrival_time)]
    timetable = timetable_kwargs(
        arrival_time=arrival_time, stat=stat, max_transfers=max_transfers, min_transfer_min=min_transfer_min
    )
    nodes = _walkable_nodes(urban_graph)
    homes = snap_nodes(nodes, origins.geometry, "origins") if len(origins) else np.empty(0, dtype=int)
    costs = np.full((len(origins), len(names)), np.nan)
    for column, name in enumerate(names):
        geometry = places.geometry[(places[category_column] == name).to_numpy()]
        if geometry.empty or origins.empty:
            continue
        cost = multi_source_dijkstra(
            urban_graph,
            source_nodes=_entrances(nodes, geometry, entrance_distance),
            weight=weight_type,
            reverse=True,
            output="distances",
            **timetable,
        )
        costs[:, column] = cost.reindex(homes).replace(np.inf, np.nan).to_numpy(float)

    known = np.where(np.isnan(costs), np.inf, costs)
    last = known.argmax(axis=1)
    whole = known.max(axis=1)
    columns = {f"to_{name}": costs[:, column] for column, name in enumerate(names)}
    columns.update({f"needs_within_{limit:g}": (known <= limit).sum(axis=1) for limit in limits})
    columns["to_all_needs"] = np.where(np.isfinite(whole), whole, np.nan)
    columns["last_need"] = np.array(names, dtype=object)[last]
    columns["missing"] = [", ".join(str(names[i]) for i in np.flatnonzero(row)) for row in known > limits[0]]
    result = origins.assign(**columns)
    result.attrs["needs"] = names
    return result


def _entrances(nodes: gpd.GeoDataFrame, places: gpd.GeoSeries, distance: float) -> np.ndarray:
    """Graph nodes from which the places are entered: the nearest one, for polygons all within ``distance``."""
    nearest = snap_nodes(nodes, places, "places")
    polygons = places[places.geom_type.isin(["Polygon", "MultiPolygon"])]
    if polygons.empty or distance <= 0:
        return pd.unique(nearest)
    points = nodes.geometry
    if not is_metric(points.crs):
        points = points.to_crs(points.estimate_utm_crs())
    _, close = points.sindex.query(polygons.to_crs(points.crs), predicate="dwithin", distance=distance)
    return pd.unique(np.concatenate([nearest, nodes.index.to_numpy()[close]]))
