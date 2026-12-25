.. meta::
   :title: ObjectNat: isochrones, service provision, visibility, noise and sunlight analysis of cities in Python
   :description: Open-source Python library for urban spatial analysis with GeoPandas: isochrones and coverage on street and public transport networks, service provision, isovists and viewsheds, noise maps, sunlight hours on the ground and facades.

.. toctree::
    :hidden:
    :maxdepth: 1

    methods/inputs
    methods/isochrones
    methods/coverage
    methods/timetable
    methods/needs
    methods/provision
    methods/visibility
    methods/noise
    methods/insolation
    methods/ecology
    methods/water
    methods/air
    methods/rasters
    methods/vectorize
    methods/skeleton
    methods/examples/index
    upgrading
    renamed

ObjectNat
=========

Object-level network and spatial analysis for cities
----------------------------------------------------

**ObjectNat** is an open-source Python library for spatial analysis of urban objects: buildings, services, street
observers and noise sources. It is developed by the IDU team at ITMO University.

|badge-black| |badge-pypi| |badge-ci| |badge-cov| |badge-license| |badge-github|

.. |badge-black| image:: https://img.shields.io/badge/code%20style-black-000000.svg
   :target: https://github.com/psf/black
   :alt: Code style: black

.. |badge-pypi| image:: https://img.shields.io/pypi/v/objectnat.svg
   :target: https://pypi.org/project/objectnat/
   :alt: PyPI version

.. |badge-ci| image:: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml
   :alt: Tests and coverage

.. |badge-cov| image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/python-coverage-comment-action-data/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/tree/python-coverage-comment-action-data
   :alt: Coverage

.. |badge-license| image:: https://img.shields.io/badge/license-BSD--3--Clause-blue.svg
   :target: https://opensource.org/licenses/BSD-3-Clause
   :alt: License

.. |badge-github| image:: https://img.shields.io/badge/GitHub-IDUclub%2FObjectNat-181717?logo=github
   :target: https://github.com/IDUclub/ObjectNat
   :alt: GitHub

----

Overview
--------

ObjectNat works with GeoPandas data and with street graphs (``iduedu.UrbanGraph``) built by
`IduEdu <https://github.com/IDUclub/IduEdu>`__ from OpenStreetMap and GTFS. Every method page describes what is
computed, the algorithm, the parameters and outputs with units, an example figure and the limitations.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Method
     - Result
     - Functions
   * - :doc:`methods/isochrones`
     - Area reachable from origins within a time (min) or distance (m) budget on a graph
     - :func:`~objectnat.get_graph_isochrones`, :func:`~objectnat.get_stepped_graph_isochrones`
   * - :doc:`methods/coverage`
     - Non-overlapping zones served by each service within a budget
     - :func:`~objectnat.get_graph_coverage`, :func:`~objectnat.get_stepped_graph_coverage`,
       :func:`~objectnat.get_radius_coverage`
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

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/district_passport_v5.png
   :alt: Maps of school places, transit noise, sun and open space, the criteria met by every residential building and two buildings compared
   :align: center
   :width: 100%

   :doc:`methods/examples/district_passport`: five methods for one neighbourhood and what every residential building in it
   lacks.

AI assistants can read `llms.txt <https://iduclub.github.io/ObjectNat/llms.txt>`__, a list of tasks and the functions
that solve them, and `llms-full.txt <https://iduclub.github.io/ObjectNat/llms-full.txt>`__ with all method pages.

----

Installation
------------

::

   pip install objectnat

ObjectNat supports Python 3.11–3.14 on Linux, macOS and Windows and installs IduEdu 3.8
or newer. Wheels contain the compiled extension, so ``pip`` needs no compiler; building from a source checkout requires
a Rust toolchain (`rustup <https://rustup.rs>`__). Reading GeoTIFF terrain for insolation and viewsheds requires the
optional ``rasterio`` package. Changes for code written for 3.x and 2.x are listed in :doc:`upgrading`,
replacements of functions from 0.x and 1.x in :doc:`renamed`.

----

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

Configuration
-------------

.. code-block:: python

   from objectnat import config

   config.change_logger_lvl("INFO")  # hide debug messages
   config.set_enable_tqdm(False)     # disable progress bars

----

Contributing, contacts and citation
-----------------------------------

Issues and pull requests are welcome on `GitHub <https://github.com/IDUclub/ObjectNat>`__; the workflow is described
in ``CONTRIBUTING.md``.

- `NCCR <https://actcognitive.org/>`_, National Center for Cognitive Research
- `IDU <https://idu.itmo.ru/>`_, Institute of Design and Urban Studies
- `Natalya Chichkova <https://t.me/nancy_nat>`_, project manager
- `Danila Oleynikov (Donny) <https://t.me/ddonny_dd>`_, lead software engineer

ObjectNat is distributed under the BSD 3-Clause license (``LICENSE.txt``). To cite it, use the metadata in
`CITATION.cff <https://github.com/IDUclub/ObjectNat/blob/master/CITATION.cff>`__ (on GitHub, **Cite this repository**
exports it as APA or BibTeX). Publications describing ObjectNat will be listed here.
