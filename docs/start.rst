.. meta::
   :title: Getting started with ObjectNat: installation and first maps in Python
   :description: Install ObjectNat with pip, load the example district, compute isochrones and sun hours with GeoPandas, build a street graph of your own city and find the function for your task.

Getting started
===============

ObjectNat works with GeoPandas data and with street graphs (``iduedu.UrbanGraph``) built by
`IduEdu <https://github.com/IDUclub/IduEdu>`__ from OpenStreetMap and GTFS. Every method page describes what is
computed, the algorithm, the parameters and outputs with units, an example figure and the limitations.

Installation
------------

::

   pip install objectnat

ObjectNat supports Python 3.11–3.14 on Linux, macOS and Windows and installs IduEdu 3.8
or newer. Wheels contain the compiled extension, so ``pip`` needs no compiler; building from a source checkout requires
a Rust toolchain (`rustup <https://rustup.rs>`__). Reading GeoTIFF terrain for insolation and viewsheds requires the
optional ``rasterio`` package. Changes for code written for 3.x and 2.x are listed in :doc:`upgrading`,
replacements of functions from 0.x and 1.x in :doc:`renamed`.

Quickstart
----------

:func:`~objectnat.load_example` loads ready data of one district, enough to try every method (requires
``pip install "objectnat[examples]"``):

.. code-block:: python

   from objectnat import get_graph_isochrones, load_example

   graph = load_example("graph")  # walking and public transport
   schools = load_example("services")
   isochrones = get_graph_isochrones(graph, origins=schools, weight_value_cutoff=10)  # minutes
   isochrones.explore()

Graph-based methods take an ``iduedu.UrbanGraph``. IduEdu can download a Geofabrik extract, cut the
territory out of it and build the graph from the local file instead of the Overpass API:

.. code-block:: python

   import geopandas as gpd
   import iduedu
   from iduedu import get_4326_boundary, get_intermodal_graph
   from shapely.geometry import Point

   from objectnat import get_stepped_graph_isochrones

   # Vasilyevsky Island district, Saint Petersburg (OSM relation 1114252)
   with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
       boundary = get_4326_boundary(osm_id=1114252)
       graph = get_intermodal_graph(territory=boundary, clip_by_territory=True)

   origins = gpd.GeoDataFrame(geometry=[Point(30.2706, 59.9355)], crs=4326)
   bands = get_stepped_graph_isochrones(
       graph,
       origins=origins,
       weight_type="time_min",
       weight_value_cutoff=10,  # minutes
       step=2,
       geometry_type="separate",
   )

Without the ``with`` block the same calls query the Overpass API.

Methods without a graph take GeoDataFrames directly, for example sun hours among buildings:

.. code-block:: python

   from objectnat import get_building_heights, get_insolation

   buildings = get_building_heights(buildings, storeys_column="storeys_count")
   receivers = get_insolation(buildings, "2026-06-21")

:doc:`methods/inputs` tells what the tables need and where to get heights, terrain and weather.

Methods and functions
---------------------

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Method
     - Result
     - Functions
   * - :doc:`methods/isochrones`
     - Area reachable from origins within a time (min) or distance (m) budget on a graph
     - :func:`~objectnat.get_graph_isochrones`, :func:`~objectnat.get_stepped_graph_isochrones`,
       :func:`~objectnat.get_isochrone_raster`
   * - :doc:`methods/coverage`
     - Non-overlapping zones served by each service within a budget
     - :func:`~objectnat.get_graph_coverage`, :func:`~objectnat.get_stepped_graph_coverage`,
       :func:`~objectnat.get_radius_coverage`, :func:`~objectnat.get_coverage_raster`
   * - :doc:`methods/timetable`
     - Accessibility by time of day on graphs with timetables: daily profiles, opportunities within reach,
       opening hours
     - :func:`~objectnat.get_isochrone_profile`, :func:`~objectnat.get_cumulative_opportunities`
   * - :doc:`methods/needs`
     - Everyday needs met within a short walk of every building, missing ones, time to the full set
     - :func:`~objectnat.get_everyday_needs`
   * - :doc:`methods/provision`
     - Allocation of building demand to services of limited capacity within a cost threshold
     - :func:`~objectnat.get_service_provision` and helpers
   * - :doc:`methods/visibility`
     - Visibility polygons and isovist metrics (2D), viewsheds over building heights and terrain (2.5D), catchment
       zones of many observers
     - :func:`~objectnat.get_visibility`, :func:`~objectnat.get_isovist_grid`, :func:`~objectnat.get_viewshed`,
       :func:`~objectnat.get_visibility_catchment`, :func:`~objectnat.get_viewshed_catchment`
   * - :doc:`methods/noise`
     - Sound levels (dB) around point, line and polygon sources among obstacles and vegetation
     - :func:`~objectnat.simulate_noise_grid`, :func:`~objectnat.get_road_noise`
   * - :doc:`methods/insolation`
     - Direct sun hours on the ground and on facades per floor, for a day or a period; daylight at windows
     - :func:`~objectnat.get_insolation`, :func:`~objectnat.get_facade_insolation`,
       :func:`~objectnat.get_facade_daylight`
   * - :doc:`methods/ecology`
     - Green cores, corridors and their breaks for a region, city or district; greenery in view against noise; housing
       in poor surroundings
     - :func:`~objectnat.get_ecological_network`, :func:`~objectnat.get_environment_field`,
       :func:`~objectnat.get_housing_environment`, :func:`~objectnat.get_problem_areas`
   * - :doc:`methods/water`
     - River discharge, spill arrival times and peak concentrations in rivers, lakes and coastal waters
     - :func:`~objectnat.get_water_network`, :func:`~objectnat.simulate_spill`
   * - :doc:`methods/air`
     - Mean air pollution from traffic and chimneys, with weather, street canyons and NO2 chemistry
     - :func:`~objectnat.get_road_emissions`, :func:`~objectnat.simulate_air_pollution`
   * - :doc:`methods/rasters`
     - Grid results as rasters: matplotlib plots, GeoTIFF files, folium web-map overlays
     - :func:`~objectnat.rasterize`, :class:`~objectnat.Raster`
   * - :doc:`methods/vectorize`
     - Contour lines, value bands, class outlines, slope and aspect
     - :func:`~objectnat.get_isolines`, :func:`~objectnat.get_isopolygons`, :func:`~objectnat.get_class_polygons`,
       :func:`~objectnat.get_slope_aspect`
   * - :doc:`methods/skeleton`
     - Straight skeleton of polygons: centre lines with the local width, faces of hipped roofs
     - :func:`~objectnat.get_straight_skeleton`

The computationally intensive parts (exact visibility, 2.5D lines of sight, insolation, receiver-grid noise and
provision allocation) run in parallel threads in a compiled Rust extension, ``objectnat._rust``; graph searches use
IduEdu's Numba-accelerated Dijkstra routines. :doc:`methods/examples/index` contains an executable notebook for
every method, which also opens in Google Colab.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/district_passport_v6.png
   :alt: Maps of schools, everyday needs, noise, sun, daylight, open space and greenery, the criteria met by every residential building and two buildings compared
   :align: center
   :width: 100%

   :doc:`methods/examples/district_passport`: eight indicators for one neighbourhood and what every residential
   building in it lacks.

Configuration
-------------

.. code-block:: python

   from objectnat import config

   config.change_logger_lvl("INFO")  # hide debug messages
   config.set_enable_tqdm(False)     # disable progress bars

AI assistants
-------------

AI assistants can read `llms.txt <https://iduclub.github.io/ObjectNat/llms.txt>`__, a list of tasks and the functions
that solve them, and `llms-full.txt <https://iduclub.github.io/ObjectNat/llms-full.txt>`__ with all method pages.
