.. meta::
   :title: Service coverage zones on a street network in Python
   :description: Split a city into the zones served by each school, clinic or shop along the street network, by travel time or distance, without overlaps: get_graph_coverage, get_stepped_graph_coverage and get_radius_coverage.

Coverage Zones
==============

Overview
--------

A **coverage zone** is the area served by one service (a destination) within a travel-time or distance budget,
where each place is assigned to the service that is closest along the network. Coverage differs from an isochrone in
two respects: the network search runs **towards** the services (on the reversed graph), and zones of different
services do not overlap.

- :func:`objectnat.get_graph_coverage` builds one zone per service on an ``iduedu.UrbanGraph``;
- :func:`objectnat.get_stepped_graph_coverage` splits the covered area into bands of width ``step``;
- :func:`objectnat.get_radius_coverage` is a graph-free variant: a Voronoi partition of the services limited by a
  fixed radius.

Method
------

1. Every service is snapped to its nearest graph node, or node ids are taken from ``graph_node_column`` or
   ``destination_nodes``.
2. A multi-source Dijkstra search runs on the reversed graph from all services at once, so every node is labelled
   with the service it reaches at the lowest cost (``time_min`` in minutes or ``length_meter`` in metres) within
   ``weight_value_cutoff``.
3. Voronoi cells are built around the graph nodes, and the cells of the nodes labelled with one service are
   dissolved into its zone.
4. The zones are clipped to ``mask`` (for example, a city boundary) or, without it, to the concave hull of the
   reachable nodes. ``geometry_type="radius"`` additionally clips them to buffers around the reachable nodes by the
   residual distance, at most ``off_network_distance`` (150 m by default, as for isochrones), and
   ``geometry_type="ways"`` to the buffered streets. For ``time_min`` the residual time is converted to a distance
   with the median speed (``length_meter / time_min``) of edges between reached nodes (walk edges on walk and
   intermodal graphs). When these edges have usable speeds, unreached parts of the graph do not affect the conversion.

On walk and intermodal graphs only pedestrian (``type == "walk"``) edges shape ``"ways"``, and only their end nodes
shape any geometry, as for isochrones.

Hills lengthen the travel times when the graph has slopes, see :ref:`Slopes <graph-slopes>`.

Stepped coverage labels every node with the cost to its nearest service and builds one band per cost interval of
width ``step``: Voronoi cells (``geometry_type="voronoi"``, the default), cells clipped to residual-radius buffers or streets
(``"radius"``, ``"ways"``) or independent buffers (``"separate"``).

:func:`objectnat.get_radius_coverage` reprojects the services to a local UTM zone, builds their Voronoi polygons,
clips them to the union of ``radius``-metre buffers around the services and smooths every polygon by an inward
buffer followed by a slightly smaller outward buffer, both proportional to the cube root of the polygon area. The
smoothing rounds the corners, so zones can be slightly smaller than the clipped Voronoi cells.

:func:`objectnat.get_coverage_raster` gives a smooth travel cost to the nearest service for every cell of a grid, and
which service it is. Streets and the places between them are treated as in :ref:`smooth-isochrones`.

Outputs
-------

:func:`objectnat.get_graph_coverage` and :func:`objectnat.get_radius_coverage` return one polygon per service,
indexed like the input services (join service attributes back by index).
:func:`objectnat.get_stepped_graph_coverage` returns polygons with the column ``time_min`` or ``length_meter``,
the upper bound of the interval. These results are in the CRS of the input services.
:func:`objectnat.get_coverage_raster` returns two rasters in the CRS of the graph, ``cost`` and ``zone``.

.. autofunction:: objectnat.get_graph_coverage

.. autofunction:: objectnat.get_stepped_graph_coverage

.. autofunction:: objectnat.get_radius_coverage

.. autofunction:: objectnat.get_coverage_raster

.. autoclass:: objectnat.CoverageRaster
   :no-members:

Figures
-------

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_coverage_v4.png
   :alt: Coverage zones by time, by distance and by radius
   :align: center
   :width: 100%

   Coverage zones of the example services: within 10 minutes on the intermodal graph clipped to the district,
   within 600 m of network distance, and the graph-free :func:`objectnat.get_radius_coverage` with ``radius=800``.
   Background: pedestrian streets of the graph and the district boundary.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_coverage_stepped_2types_v4.png
   :alt: Stepped coverage zones for geometry_type None and separate
   :align: center
   :width: 100%

   Stepped coverage zones up to 15 minutes in bands of 2 minutes: ``geometry_type=None`` (Voronoi cells of the
   graph nodes, clipped to the district with ``zone``) and ``"separate"`` (independent buffers). ``"radius"`` and
   ``"ways"`` clip the same Voronoi bands to the radius buffers or to the buffered streets. Background: pedestrian
   streets of the graph and the district boundary.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_coverage_raster_v4.png
   :alt: Time to the nearest school in bands of three minutes and as a smooth raster with zone borders
   :align: center
   :width: 100%

   Up to 15 minutes to the nearest school of the example data: :func:`objectnat.get_stepped_graph_coverage` in bands of
   3 minutes, and :func:`objectnat.get_coverage_raster` with buildings and water. White lines are the borders of the zones.

Limitations
-----------

- Each place is assigned to one service, the one with the lowest network cost; capacity is not considered. Use
  :doc:`provision` to allocate demand under capacity limits.
- Zone outlines between network nodes come from Voronoi cells and residual-distance buffers, not from the street
  layout; their accuracy depends on the density of graph nodes.
- :func:`objectnat.get_radius_coverage` ignores the network and barriers such as rivers or railways.

Example notebook
----------------

:doc:`examples/coverage`
