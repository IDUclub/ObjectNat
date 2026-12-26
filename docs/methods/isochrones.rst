.. meta::
   :title: Isochrones in Python: areas reachable on foot, by car and by public transport
   :description: Build isochrones from OpenStreetMap or GTFS networks as GeoDataFrames with get_graph_isochrones and get_stepped_graph_isochrones: time or distance budgets, bands, walk, drive and public transport graphs.

Isochrones
==========

Overview
--------

An **isochrone** is the area reachable from an origin within a travel-time or distance budget along a transport
network. ObjectNat builds isochrones on an ``iduedu.UrbanGraph`` prepared by `IduEdu
<https://github.com/IDUclub/IduEdu>`__ (walk, drive, public transport or intermodal graph).
:func:`objectnat.get_graph_isochrones` returns one polygon per origin; :func:`objectnat.get_stepped_graph_isochrones`
splits the reachable area into bands of width ``step``.

Method
------

1. Every origin is snapped to its nearest graph node, or node ids are taken from ``graph_node_column`` or
   ``origin_nodes``.
2. A Dijkstra search runs outward from the origins along the edge direction, with edge weights ``time_min``
   (minutes, default) or ``length_meter`` (metres), up to ``weight_value_cutoff``. The searches of all origins run in
   one parallel call of IduEdu's Numba routines.
3. The reachable nodes are turned into a polygon according to ``geometry_type``. The residual budget of a node
   (cutoff minus its cost) is converted to a distance. For ``time_min``, the conversion uses the median speed
   (``length_meter / time_min``) of edges between nodes reached from that origin (walk edges on walk and intermodal
   graphs). When these edges have usable speeds, unreached parts of the graph do not affect the conversion.
   The geometry is then built as follows:

   - ``"radius"`` (default): union of buffers around the reachable nodes; the radius of a buffer is the residual
     distance of its node, but at most ``off_network_distance`` (150 m by default);
   - ``"ways"``: reachable edges buffered by ``road_buffer_size`` metres, limited by buffers of the full residual
     distance;
   - ``"separate"``: buffers of ``buffer_factor`` × residual distance around the reachable nodes, merged into one
     polygon.

4. The result is clipped to ``zone`` when it is given.

**Why the radius is capped.** A buffer by the whole residual distance assumes that a person can walk straight from
a node in any direction for the rest of the budget, across blocks, courtyards and water. At the origin this is the
whole budget, so a 10-minute walk isochrone becomes a disc of about 800 m whatever the street layout. The cap
follows the approach of trip planners such as OpenTripPlanner and Conveyal R5: the search runs along the network,
and only the last stretch from a street to a place, at most ``off_network_distance``, is walked off the network. The
isochrone then follows the streets that are actually reachable and narrows where they end. ``off_network_distance=None``
gives the uncapped buffers.

On walk and intermodal graphs only pedestrian edges (``type == "walk"``) shape ``"ways"``, and only their end nodes
shape any geometry: transit route nodes take part in the search, but their cost includes the boarding wait, and
several route nodes can share one stop location.

Stepped isochrones assign every reachable node to the interval ``[0, step), [step, 2 * step), …`` that contains its
cost, up to ``weight_value_cutoff`` (by default the cost of the farthest reachable node), and build one band per
interval:
``geometry_type="voronoi"`` uses Voronoi cells around the nodes, ``"radius"`` and ``"ways"`` clip these cells to the
residual-radius buffers or to the buffered streets, and ``"separate"`` builds independent buffers per interval.
With several origins, the bands describe their combined reachability: each node keeps the cost from its nearest
origin. The column ``time_min`` or ``length_meter`` contains the upper bound of the interval.

.. _smooth-isochrones:

Smooth rasters
--------------

:func:`objectnat.get_isochrone_raster` gives the travel cost of every cell of a grid instead of polygons, so the map has a
continuous gradient without bands. The network search is the same, the rest differs:

1. The cost is calculated at every point of every reached street, from the cheaper end of the edge.
2. From the streets people walk on into blocks and yards, around ``buildings`` and ``barriers`` such as water. This is
   the eikonal equation solved by the fast marching method in Rust, so distances have no preferred directions.
3. Every street keeps its cost in the network, and a walk off the street ends at the next one. Without this rule the
   walk would cut through blocks and the isochrone would be larger than the network allows.
4. Cells inside buildings and yards without a way in get the cost of the nearest reached cell plus the straight way from
   there, because maps often miss the passage. Cells of ``barriers`` stay empty.

.. code-block:: python

   from objectnat import get_isochrone_raster, load_example

   time = get_isochrone_raster(
       load_example("graph"), origins=stop, weight_value_cutoff=15, buildings=load_example("buildings")
   )
   time.plot(cmap="viridis", interpolation="bilinear")

The result is a :class:`objectnat.Raster`, see :doc:`rasters`. :func:`objectnat.get_isopolygons` turns it into bands of any
width without another search. :func:`objectnat.get_coverage_raster` does the same for services, see :doc:`coverage`.

.. _graph-slopes:

Slopes
------

Isochrones, coverage zones, provision and every other method on a graph take the travel times of the graph, so hills
matter as soon as the graph knows them. IduEdu adds heights to the nodes and slopes to the edges
(``add_elevation``: a GeoTIFF, points or contour lines with heights, or a function) and changes the times by a speed
model (``apply_grade_speed``: ``"tobler"`` for walking, ``"cycling"``, or a function):

.. code-block:: python

   hilly = graph.add_elevation("terrain.tif").apply_grade_speed("tobler", edge_types=["walk"])
   isochrones = get_graph_isochrones(hilly, origins=points, weight_value_cutoff=15)

An edge that serves both directions, as the streets of a walking graph do, gets the mean time of the way up and the way
down. To tell them apart the graph needs one edge per direction. ``weight_type="length_meter"`` ignores slopes.

Outputs
-------

GeoDataFrames in the CRS of the input origins. :func:`objectnat.get_graph_isochrones` has one row per origin with
``source_node`` and the input attributes; :func:`objectnat.get_stepped_graph_isochrones` has one row per band
and the column ``time_min`` or ``length_meter``, whichever ``weight_type`` is.

.. autofunction:: objectnat.get_graph_isochrones

.. autofunction:: objectnat.get_stepped_graph_isochrones

.. autofunction:: objectnat.get_isochrone_raster

Figures
-------

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrones_v4.png
   :alt: Isochrones with geometry_type ways and radius, and isochrones of three origins
   :align: center
   :width: 100%

   15-minute isochrone on the intermodal graph of Vasilyevsky Island with ``geometry_type="ways"`` and
   ``"radius"``, and 8-minute ``"radius"`` isochrones of three origins (one polygon per origin). Background: pedestrian streets of the graph and the district boundary.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrones_stepped_v4.png
   :alt: Stepped isochrones with geometry_type ways, radius and separate
   :align: center
   :width: 100%

   Stepped isochrones up to 15 minutes in bands of 3 minutes, ``geometry_type="ways"``, ``"radius"`` and
   ``"separate"``; ``time_min`` is the upper bound of the band. Background: pedestrian streets of the graph and the district boundary.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrone_raster_v4.png
   :alt: Isochrone in bands of two minutes and as a smooth raster
   :align: center
   :width: 100%

   Twelve minutes from the black point: :func:`objectnat.get_stepped_graph_isochrones` with
   ``geometry_type="separate"`` in bands of 2 minutes, and :func:`objectnat.get_isochrone_raster` with buildings and water.

Limitations
-----------

- Travel times are those stored in the graph (``time_min``), or taken from its timetable with ``departure_time``
  (see :doc:`timetable`); congestion and turn penalties are not considered.
- The polygon outside the network is an interpolation. ``"radius"`` assumes straight-line movement for at most
  ``off_network_distance`` from the streets; ``"separate"`` assumes it for the whole residual budget and therefore
  overestimates reach across blocks without paths.
- Origins are snapped to the nearest graph node; the access distance from the origin to that node is not added. The log
  warns about origins farther than 500 m from the network.

Example notebook
----------------

:doc:`examples/isochrones`
