ObjectNat
=========

Object-oriented Network Analysis Tools
--------------------------------------

.. |badge-black| image:: https://img.shields.io/badge/code%20style-black-000000.svg
   :target: https://github.com/psf/black
   :alt: Code style: black

.. |badge-pypi| image:: https://img.shields.io/pypi/v/objectnat.svg
   :target: https://pypi.org/project/objectnat/
   :alt: PyPI version

.. |badge-ci| image:: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml
   :alt: Tests and coverage

.. |badge-coverage| image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/python-coverage-comment-action-data/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/tree/python-coverage-comment-action-data
   :alt: Coverage

.. |badge-license| image:: https://img.shields.io/badge/license-BSD--3--Clause-blue.svg
   :target: https://opensource.org/licenses/BSD-3-Clause
   :alt: License

.. |badge-docs| image:: https://img.shields.io/badge/docs-latest-4aa0d5?logo=readthedocs
   :target: https://iduclub.github.io/ObjectNat/
   :alt: Docs

|badge-black| |badge-pypi| |badge-ci| |badge-coverage| |badge-license| |badge-docs|

`РИДМИ (Russian) <https://github.com/IDUclub/ObjectNat/blob/master/README_RU.rst>`__

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/master/docs/_static/ONlogo.svg
   :align: center
   :width: 400
   :alt: ObjectNat logo


**ObjectNat** is an open-source Python library for city analysis, building by building, developed by the IDU team at ITMO
University. Give it buildings and a street graph, get maps and tables back. It answers questions such as:

- where people can get on foot or by public transport in a given time, and which places a home lacks nearby;
- who gets a place in a school or clinic when they are full;
- what is seen from a street, how loud it is, how much sun and daylight reach the ground and the windows, what people
  breathe there;
- how green areas hold together, and where the water carries a spill.

Inputs and outputs are GeoPandas GeoDataFrames, street graphs come from `IduEdu <https://github.com/IDUclub/IduEdu>`__, and
the computationally intensive parts run in a compiled Rust extension.

Begin with `Getting started <https://iduclub.github.io/ObjectNat/start.html>`__ or the `example notebooks <https://iduclub.github.io/ObjectNat/methods/examples/index.html>`__; the rest is in the
`documentation <https://iduclub.github.io/ObjectNat/>`__ (`in Russian <https://iduclub.github.io/ObjectNat/ru/>`__). The methods also work without code, in `QGIS <https://plugins.qgis.org/plugins/objectnat_qgis/>`__.
`Upgrading <https://iduclub.github.io/ObjectNat/upgrading.html>`__ helps with code written for older versions. AI assistants can read
`llms.txt <https://iduclub.github.io/ObjectNat/llms.txt>`__.

**District passport** (`example <https://iduclub.github.io/ObjectNat/methods/examples/district_passport.html>`__, `open in Colab <https://colab.research.google.com/github/IDUclub/ObjectNat/blob/master/docs/methods/examples/district_passport.ipynb>`__): eight
indicators for one neighbourhood and what every residential building in it lacks.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/district_passport_v6.png
   :align: center
   :width: 100%
   :alt: Maps of schools, everyday needs, noise, sun, daylight, open space and greenery, the criteria met by every residential building and two buildings compared

----

Methods
-------

Accessibility
~~~~~~~~~~~~~

**Isochrones** (`docs <https://iduclub.github.io/ObjectNat/methods/isochrones.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/isochrones.html>`__).
``get_graph_isochrones`` and ``get_stepped_graph_isochrones`` return the area reachable from origins within a
travel time (minutes) or network distance (metres) on an ``iduedu.UrbanGraph``, as one polygon per origin or as
bands of width ``step``. The polygon is built from residual-distance buffers around the reachable nodes, at most
``off_network_distance`` (150 m) off the streets (``"radius"``), from the buffered reachable streets (``"ways"``) or
from merged buffers (``"separate"``). ``get_isochrone_raster`` gives the travel cost of every place as a smooth raster,
without bands, and walks around buildings and water.

**Coverage zones** (`docs <https://iduclub.github.io/ObjectNat/methods/coverage.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/coverage.html>`__).
``get_graph_coverage`` and ``get_stepped_graph_coverage`` assign every place to the service it reaches at the lowest
network cost within a budget (search on the reversed graph, Voronoi cells of graph nodes), so zones do not overlap.
``get_coverage_raster`` shows the cost to the nearest service without bands, and ``get_radius_coverage`` is a graph-free
variant with a fixed radius.

**Timetables** (`docs <https://iduclub.github.io/ObjectNat/methods/timetable.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/timetable.html>`__).
On a graph with a timetable (GTFS or generated) isochrones and coverage take a departure or arrival
time, a time window summarised by a median or percentile and a transfer limit. ``get_isochrone_profile`` shows how
the reach of a place changes over the day, and ``get_cumulative_opportunities`` counts the services reachable from
every building, optionally only those open at the arrival time.

**Everyday needs** (`docs <https://iduclub.github.io/ObjectNat/methods/needs.html>`__).
``get_everyday_needs`` checks the 15-minute city for every building: which of the everyday needs (groceries, school,
clinic, park, stop) are met within 10 and 15 minutes, which are missing and how long it takes to have them all.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrones_stepped_v4.png
   :align: center
   :width: 100%
   :alt: Stepped isochrones with geometry_type ways, radius and separate, bands of 3 minutes

**Service provision** (`docs <https://iduclub.github.io/ObjectNat/methods/provision.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/provision.html>`__).
``get_service_provision`` allocates building demand to services with limited capacity using a gravity-based
probabilistic model over a dense or pandas-sparse cost matrix and a normative threshold. It returns a
``ProvisionResult`` with the sparse flow matrix and per-building and per-service metrics (``provision_value`` is the
share of demand supplied within the threshold); helpers join the metrics to GeoDataFrames, build link lines,
drop links beyond a shorter threshold and clip the result to an area.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/provision_map_links_v4.png
   :align: center
   :width: 100%
   :alt: Provision value of residential buildings and building–school links within and beyond a 10-minute threshold

Environment
~~~~~~~~~~~

**Visibility** (`docs <https://iduclub.github.io/ObjectNat/methods/visibility.html>`__, examples: `2D <https://iduclub.github.io/ObjectNat/methods/examples/visibility.html>`__,
`2.5D <https://iduclub.github.io/ObjectNat/methods/examples/viewshed.html>`__). ``get_visibility`` computes the exact visibility polygon (isovist) of
each observer among obstacles treated as walls of infinite height and, with ``isovist_metrics=True``, area,
compactness, occlusivity, radial statistics, drift and visible share; ``get_isovist_grid`` maps these metrics over
an area. ``get_viewshed`` uses building heights and terrain: a grid cell is visible when the line of sight from the
eye (by default 1.6 m above the ground or a roof) to the cell passes above every wall and the ground.
``get_visibility_catchment`` and ``get_viewshed_catchment`` count, for every cell, the observers that see it
(``get_observer_points`` places observers along streets); ``rasterize`` draws the counts as a raster.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/viewshed_vs_visibility_v2.png
   :align: center
   :width: 100%
   :alt: 2D visibility polygon, street-level viewshed and roof-level viewshed

**Noise** (`docs <https://iduclub.github.io/ObjectNat/methods/noise.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/noise.html>`__). ``simulate_noise_grid``
computes sound levels on a receiver grid from point, line and polygon sources: direct paths and
reflections with geometric spreading, air absorption, wall absorption and vegetation attenuation, and diffraction
around building corners into their shadows, summed as energies. With building heights the sound also goes over the
roofs into yards, with ``terrain`` hills cast sound shadows, and ``ground_absorption`` adds the reflection from the
ground. ``get_road_noise`` takes the levels of streets from their class. Background: `wiki <https://github.com/IDUclub/ObjectNat/wiki/Noise-simulation>`__.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/noise_grid_paths_v4.png
   :align: center
   :width: 100%
   :alt: Noise levels on a receiver grid and the levels added by reflections and by diffraction

**Insolation** (`docs <https://iduclub.github.io/ObjectNat/methods/insolation.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/insolation.html>`__).
``get_insolation`` follows the sun (NOAA solar position) through a day or a period and returns, on a ground grid
among buildings of known height and optional terrain (GeoDataFrame, GeoTIFF or array), the daily hours of direct
sun, including ground with no direct sun, the hours on the worst day and the longest continuous sunlit period, for
which insolation norms set a minimum; ``rasterize`` draws them as a raster. ``get_facade_insolation`` computes the same quantities
for facade points on every floor and checks them against a norm.
With ``building_details=True``, both methods use OSM roof shapes, building parts and raised volumes, and
``trees`` adds shade from tree crowns. ``get_facade_daylight`` measures the daylight at windows: the share of sky they
see and the distance to the building opposite.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/insolation_shadows_2026-06-21_v3.gif
   :align: center
   :width: 520
   :alt: Ground shadows of a residential district on 21 June, 15-minute frames

**Air pollution** (`docs <https://iduclub.github.io/ObjectNat/methods/air.html>`__).
``get_road_emissions`` estimates exhaust from traffic. ``simulate_air_pollution`` maps its mean concentration with hourly
weather and streets between buildings, and ``to_no2`` splits nitrogen oxides into NO2 and NO.

Nature
~~~~~~

**Ecological network** (`docs <https://iduclub.github.io/ObjectNat/methods/ecology.html>`__, `example <https://iduclub.github.io/ObjectNat/methods/examples/ecological_network.html>`__).
``get_ecological_network`` finds the green cores of a region, city or district, joins them by corridors along water,
streets and greenery, and shows where the corridors are weak or broken. ``get_environment_field`` compares the greenery
in view with traffic noise at street level; ``get_housing_environment`` and ``get_problem_areas`` find the housing in poor
surroundings and the cause.

**Water network and spills** (`docs <https://iduclub.github.io/ObjectNat/methods/water.html>`__).
``get_water_network`` estimates river discharge from mapped waterways and runoff. ``simulate_spill`` maps arrival times
and peak concentrations in rivers, lakes and coastal waters.

Tools
~~~~~

**Rasters** (`docs <https://iduclub.github.io/ObjectNat/methods/rasters.html>`__). Grid results (insolation and noise receivers, catchment cells, isovist fields from
``get_isovist_grid``) are converted to rasters with ``rasterize``; a ``Raster`` can be drawn with matplotlib,
written to a GeoTIFF file or shown on a folium web map with ``explore``.

**Raster vectorization and terrain** (`docs <https://iduclub.github.io/ObjectNat/methods/vectorize.html>`__).
``get_isolines`` traces contour lines, ``get_isopolygons`` makes value bands and ``get_class_polygons`` follows the cell
edges of raster classes. ``get_slope_aspect`` calculates slope and downhill direction from an elevation raster.

**Straight skeleton** (`docs <https://iduclub.github.io/ObjectNat/methods/skeleton.html>`__).
``get_straight_skeleton`` returns the centre lines of polygons with the distance to the boundary (half the local
width of a road or river polygon) or the faces of a hipped roof over building outlines, in 2D or 3D.

----

Installation
------------

::

    pip install objectnat

Try it on ready data of one district (``pip install "objectnat[examples]"``)::

    from objectnat import get_graph_isochrones, load_example

    graph = load_example("graph")  # walking and public transport
    schools = load_example("services")
    isochrones = get_graph_isochrones(graph, origins=schools, weight_value_cutoff=10)  # minutes
    isochrones.explore()

ObjectNat supports Python 3.11–3.14 on Linux, macOS and Windows and installs IduEdu 3.8
or newer. Wheels include the compiled extension ``objectnat._rust``, so ``pip`` needs no compiler. Installing from a
source checkout (``pip install .``) builds the extension and requires a Rust toolchain
(`rustup <https://rustup.rs>`__). GeoTIFF terrain requires the optional ``rasterio`` package.

`Input data <https://iduclub.github.io/ObjectNat/methods/inputs.html>`__ tells which columns the tables need and where to get heights, terrain and weather.

----

QGIS
----

The `ObjectNat plugin <https://plugins.qgis.org/plugins/objectnat_qgis/>`__ adds isochrones, coverage zones, provision, visibility,
noise, sunlight and centre lines to the Processing toolbox of QGIS 3.34 or newer, QGIS 4 included. No code is needed, the
interface is in English and Russian. If the plugin manager does not find it, turn on *Show also experimental plugins* in
its settings: versions before 0.3.1 are marked so. More in the `description of the plugin <https://github.com/IDUclub/ObjectNat/blob/master/qgis_plugin/README.md>`__.

----

Street graphs from IduEdu
-------------------------

Graph-based methods take an ``iduedu.UrbanGraph`` (nodes and edges as GeoDataFrames, edge weights ``time_min`` and
``length_meter``) and use IduEdu's Dijkstra routines; ObjectNat does not build graphs itself. IduEdu
can download a Geofabrik extract and cut the territory out of it, so no Overpass request is needed::

    import iduedu
    from iduedu import get_4326_boundary, get_intermodal_graph

    with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
        boundary = get_4326_boundary(osm_id=1114252)
        graph = get_intermodal_graph(territory=boundary, clip_by_territory=True)

Without the ``with`` block the same calls query the Overpass API.

----

Configuration
-------------

::

    from objectnat import config

    config.change_logger_lvl("INFO")   # hide debug messages
    config.set_enable_tqdm(False)      # disable progress bars

----

Contacts
--------

- `NCCR <https://actcognitive.org/>`_, National Center for Cognitive Research
- `IDU <https://idu.itmo.ru/>`_, Institute of Design and Urban Studies
- `Natalya Chichkova <https://t.me/nancy_nat>`_, project manager
- `Danila Oleynikov (Donny) <https://t.me/ddonny_dd>`_, lead software engineer

Contributions are described in `CONTRIBUTING.md <https://github.com/IDUclub/ObjectNat/blob/master/CONTRIBUTING.md>`__.

----

Citing ObjectNat
----------------

Citation metadata is kept in
`CITATION.cff <https://github.com/IDUclub/ObjectNat/blob/master/CITATION.cff>`__; on GitHub,
**Cite this repository** in the repository sidebar exports it as APA or BibTeX. Publications describing ObjectNat
will be listed here.
