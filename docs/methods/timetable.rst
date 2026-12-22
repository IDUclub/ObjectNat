.. meta::
   :title: Public transport accessibility by time of day in Python
   :description: Isochrones and cumulative opportunities on GTFS or generated timetables: departure and arrival times, percentiles of a time window, transfer limits, daily profiles and opening hours of services.

Timetables
==========

Overview
--------

Since IduEdu 3.6 an ``iduedu.UrbanGraph`` can carry a **timetable**: GTFS graphs get the trips of one service day,
and OSM graphs get generated trips from ``iduedu.generate_timetable`` (a fixed headway per route, estimated by
IduEdu's headway model when OSM has no ``interval`` tag). With a timetable, the cost of a trip depends on when it
starts: the wait at a stop is the time until the next departure, and at night there may be none.

ObjectNat uses the timetable in three ways:

- the isochrone and coverage functions accept a departure or arrival time, a summary of a time window and transfer
  limits;
- :func:`objectnat.get_isochrone_profile` builds the isochrones of one place for a series of departure times;
- :func:`objectnat.get_cumulative_opportunities` counts the opportunities reachable from every object, optionally
  only those open at the arrival time.

Without these arguments every function works as before, with the mean waits stored in the graph.

Time arguments
--------------

``departure_time`` (isochrones) and ``arrival_time`` (coverage, opportunities) take ``"HH:MM"`` or a window
``(start, end)`` / ``(start, end, step_min)``. A window is searched once per departure, and ``stat`` combines the
costs:

- ``"mean"`` (the default of IduEdu), ``"median"``, ``"min"`` or ``"max"``;
- a percentile as a number, for example ``85`` for the cost met in 85% of the departures: a reliable isochrone.

The cutoff applies to the combined cost (IduEdu 3.6.1+), so one slow departure does not drop a place.

``max_transfers`` limits the number of transfers between vehicles (``0``: only direct trips), and
``min_transfer_min`` sets the shortest transfer time.

On OSM graphs the generated trips start at a random phase of their headway, so the result of a single minute is
one possible schedule. Use a window there; exact times are meaningful on GTFS graphs.

Daily profile
-------------

:func:`objectnat.get_isochrone_profile` repeats :func:`objectnat.get_graph_isochrones` for every departure time,
with a departure window of ``window_min`` minutes (30 by default) summarised by ``stat`` (median by default), and
adds the columns ``departure_time`` and ``area``. Plotting ``area`` against ``departure_time`` shows when a place is
best connected and when it falls back to walking.

.. autofunction:: objectnat.get_isochrone_profile

Cumulative opportunities
------------------------

:func:`objectnat.get_cumulative_opportunities` gives every object of ``gdf_from`` (buildings, grid cells) the
number of opportunities of ``gdf_opportunities`` within ``weight_value_cutoff``, or their sum by ``weight_column``
(capacity, jobs), and the cost to the nearest one. The search runs from the opportunities over the reversed graph,
once per opportunity location.

With ``opens_column`` and ``closes_column`` only opportunities open at ``arrival_time`` (or for the whole arrival
window) are counted, so the same buildings can be compared during the working day and in the evening.

.. autofunction:: objectnat.get_cumulative_opportunities

Examples
--------

The graph needs a timetable, for example a generated one:

.. code-block:: python

    import iduedu
    import objectnat as on

    graph = iduedu.get_intermodal_graph(territory=boundary)
    graph = iduedu.generate_timetable(graph, start_time="05:00", end_time="25:00", seed=0)

Reliable isochrone: 20 minutes from a place in 85% of the departures between 07:00 and 09:00.

.. code-block:: python

    iso = on.get_graph_isochrones(
        graph, gdf_origins=origin, weight_value_cutoff=20, departure_time=("07:00", "09:00", 2), stat=85
    )

Schools reachable from every building by 08:00, and what transfers add:

.. code-block:: python

    window = ("07:30", "08:30", 5)
    morning = on.get_cumulative_opportunities(
        graph, gdf_from=buildings, gdf_opportunities=schools, weight_value_cutoff=20, arrival_time=window, stat="median"
    )
    direct = on.get_cumulative_opportunities(
        graph, gdf_from=buildings, gdf_opportunities=schools, weight_value_cutoff=20, arrival_time=window,
        stat="median", max_transfers=0,
    )
    lost_without_transfers = morning["opportunities"] - direct["opportunities"]

Opening hours: schools open from 08:00, some until 15:00, some until 19:00 or 21:00.

.. code-block:: python

    for arrival in ["10:00", "17:00", "20:30"]:
        open_now = on.get_cumulative_opportunities(
            graph, gdf_from=buildings, gdf_opportunities=schools, weight_value_cutoff=20, arrival_time=arrival,
            opens_column="opens", closes_column="closes",
        )

Transit noise by hour: the timetable gives the number of trips per hour on every route section, and a line
source of ``N`` vehicles per hour is ``10 lg N`` dB louder than one vehicle. Coincident sections add up as
energies, so the sections can be passed as they are.

.. code-block:: python

    import numpy as np

    starts = graph.timetable[graph.timetable["stop_position"] == 0]
    trips = starts.groupby(["pattern_id", starts["departure_min"] // 60 % 24]).size().unstack(fill_value=0)
    edges = graph.edges_gdf
    transit = edges[edges["type"].isin(["bus", "trolleybus", "tram"]) & edges["pattern_id"].notna()]

    n = transit["pattern_id"].map(trips[8]).fillna(0).to_numpy()  # 08:00-09:00
    sources = transit.loc[n > 0, ["geometry"]].assign(source_noise_db=58 + 10 * np.log10(n[n > 0]))
    noise = on.simulate_noise_grid(sources, buildings, None, 1000, target_noise_db=45)

Generated OSM timetables keep one headway for the whole day, so this noise changes only when routes stop at
night; GTFS timetables give the real peaks.

Limitations
-----------

- Generated OSM timetables are a model: headways come from OSM tags or IduEdu's headway model, with one headway per
  route for the whole service day. Use windows and percentiles on them.
- Objects and opportunities are attached to the nearest walkable graph node; the access distance is not added.
- The level of one vehicle per hour in the noise example (58 dB at 1 m) is an illustrative calibration.

Example notebook
----------------

:doc:`examples/timetable`
