.. meta::
   :title: Ecological network and green, quiet surroundings of a city in Python
   :description: Build the ecological network of a region, city or district from OpenStreetMap and land cover: green cores, corridors and their breaks. Map greenery in view against traffic noise and find housing in poor surroundings.

Ecological network
==================

Overview
--------

Parks and woods support a city better when they are connected. :func:`objectnat.get_ecological_network` finds the
green **cores** of a territory, joins them by **corridors** along water, streets and existing greenery, and shows where
the corridors are weak or broken. It works at three levels that nest in each other: region, city and district.

:func:`objectnat.get_environment_field` looks at the same territory from the ground: how much greenery is in view and
how loud the traffic is. :func:`objectnat.get_housing_environment` and :func:`objectnat.get_problem_areas` turn this
field into the share of housing that stands in poor surroundings.

All functions take GeoPandas layers with OpenStreetMap tags, as ``iduedu.get_osm_features`` returns them, and,
optionally, a land cover raster with the classes of ESA WorldCover. Nothing is specific to one country or climate.

Network
-------

**Greenery.** Green polygons and the tree, shrub and grass classes of the land cover are drawn on one grid; buildings
and water are cut out. The land cover finds woods that nobody has mapped, and seas, which OpenStreetMap has only as
a coastline.

**Trees.** Single trees and tree rows passed as ``trees`` are drawn as crowns of 40 m². They draw corridors to green
streets and count in the state of a corridor, but a row of trees is no park and makes no cores or nodes.

**Cores** are woods, parks and protected nature at least ``massif_ha`` large and ``massif_width`` wide.
Land among houses, private gardens and allotments are not cores.

**Nodes** are smaller parks. A park becomes a node only where many people live farther than ``node_reach`` from every
core, so the map keeps the parks that matter and leaves out the rest.

**Courtyards** are green land among houses that lies away from public streets, public parks and banks. They are never
nodes, and corridors pay a high price for crossing them.

**Axes** are the banks of wide water, both shores of an island included, and the course of long rivers and canals. In
a city or district the corridors of the level above are axes too.

**Corridors** join cores, nodes and axes by the cheapest tree of paths over a resistance raster: greenery and banks are
cheap, bare ground costs more, and buildings, large roads and railways are dear. Second routes are added where the way
round along the network is more than 2.5 times longer than the direct one, and cross links where dense housing is left
aside. Ends of axes do not hang loose: each is led to the nearest park or line within ``loop_max``. The course of a
river may still end at the border of the territory, because it goes on behind it. Every turn has a price
(``turn``), so corridors run straight; the turns that remain are rounded.

**State.** The share of greenery in the band of a corridor, buildings and water left out, decides its state along
the way:

- ``holds``: at least a half;
- ``weak``: at least a fifth;
- ``broken``: less than a fifth.

Levels
------

What matters depends on the scale of the map, so each level has sizes of its own:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * -
     - ``"region"``
     - ``"city"``
     - ``"district"``
   * - Smallest core
     - 1000 ha
     - 50 ha
     - 4 ha
   * - Smallest node
     - 300 ha
     - 5 ha
     - 0.7 ha
   * - Width of a corridor
     - 1 km
     - 300 m
     - 60 m
   * - Cell of the land cover grid
     - 100 m
     - 10 m
     - 5 m

Pass the network of the region as ``parent`` of the city, and that of the city as ``parent`` of its district: what
holds the level above then holds the lower one too, and the ``level`` column tells which level an element
belongs to.

.. code-block:: python

   from dataclasses import replace

   from objectnat import NetworkScale, get_ecological_network

   city = get_ecological_network(city_border, greenery, land_cover=land_cover, buildings=buildings, streets=streets)
   district = get_ecological_network(
       district_border, greenery, land_cover=land_cover, buildings=buildings, streets=streets,
       scale=replace(NetworkScale.district(), massif_ha=2),  # any size can be changed
       parent=city,
   )

.. autofunction:: objectnat.get_ecological_network

.. autoclass:: objectnat.EcologicalNetwork
   :no-members:

.. autoclass:: objectnat.NetworkScale
   :members: region, city, district

Environment at street level
---------------------------

**Greenery in view.** From every place the greenery within 150 m is counted that a person at eye height sees over the
buildings (:doc:`visibility`, the 2.5D method). Trees weigh more than parks without tree cover and lawns, and the
weight falls as the size of a tree in view does: twice as far, a quarter of the weight, in full up to 25 m. About a
dozen crowns nearby make a quiet place neutral.

**Noise.** Streets, by their class (:func:`objectnat.get_road_noise`), and tram lines are the sources of
:func:`objectnat.simulate_noise_grid`, with
diffraction around the buildings and without reflections. The load is 0 at 55 dB and 1 at 75 dB.

**Score.** The two are joined into one number from -1 (nothing green in view, loud) through 0 (neutral) to 1 (green
and quiet). Noise lowers the score the more, the less greenery there is.

.. autofunction:: objectnat.get_environment_field

.. autoclass:: objectnat.EnvironmentField
   :no-members:

Housing in poor surroundings
----------------------------

The field must not be averaged over a district: a large park would hide the bare blocks beside it. Instead,
:func:`objectnat.get_housing_environment` reads the field within 35 m of every home and tells why its surroundings are
poor: ``green`` (little greenery), ``noise`` or ``both``. :func:`objectnat.get_problem_areas` sums up the floor area of
such homes by hexagons or by your own zones. These sums can be passed from districts up to the city and the region.

.. autofunction:: objectnat.get_housing_environment

.. autofunction:: objectnat.get_problem_areas

Limitations
-----------

- The network shows where greenery is connected on the map. It does not model single species, and it does
  not tell where trees can be planted: pipes, cables and land ownership are not taken into account.
- Protected areas are used only when they are passed as ``reserves``.
- Noise levels follow from street classes, not from traffic counts, so they compare places and are no measurement.
- Homes and their floor area come from ``building``, ``building:levels`` and ``height`` or from ``floor_area_column``. Where these
  tags are missing, the default number of storeys makes the result rough.
- The land cover has cells of 10 m, so single trees in streets are seen mainly when they are passed as ``trees``.

Example notebook
----------------

:doc:`examples/ecological_network`
