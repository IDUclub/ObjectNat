.. meta::
   :title: Urban analysis example notebooks in Python with GeoPandas
   :description: Jupyter notebooks for ObjectNat: isochrones, coverage zones, timetables, travel-time matrices, service provision, isovists, viewsheds, noise maps and sunlight hours for a district of Saint Petersburg.

Examples
========

Each notebook runs end to end, on your computer or in Google Colab: the button **Open in Colab** under the title of a
notebook opens it in the browser with nothing to install. The notebooks use the example data described
:ref:`below <example-data>`. Every notebook ends with a section *Your own area*, which shows what to replace to get
the same results for another territory; where that section builds a street graph, it first downloads a Geofabrik
extract, which can be large.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Notebook
     - Content
   * - :doc:`district_passport`
     - Eight indicators for every building of one neighbourhood: schools and places in them, everyday needs, transit
       noise, sun, daylight, open space and greenery in view
   * - :doc:`isochrones`
     - Isochrones and stepped isochrones on an intermodal graph, all geometry types
   * - :doc:`coverage`
     - Coverage zones by time and distance, stepped coverage, graph-free radius coverage
   * - :doc:`timetable`
     - Graph with a generated timetable: reliable isochrones, daily profile, schools within reach, transfers,
       opening hours, transit noise by hour
   * - :doc:`calculate_od_matrix`
     - Building-to-service travel-time matrix with IduEdu, as used in the provision example
   * - :doc:`provision`
     - Service provision, recalculation with a shorter threshold, clipping, sparse matrices
   * - :doc:`visibility`
     - Exact 2D visibility polygons, isovist metrics and isovist fields, visibility catchment
   * - :doc:`viewshed`
     - 2.5D viewsheds over building heights, comparison with 2D visibility, viewshed catchment, terrain
   * - :doc:`noise`
     - Noise on a receiver grid with reflections, diffraction, roofs and terrain
   * - :doc:`insolation`
     - Ground sun hours for a day and a period, terrain, facade insolation per floor with a norm check
   * - :doc:`ecological_network`
     - Ecological network of a district, greenery in view against noise, housing in poor surroundings

.. _example-data:

Example data
------------

The notebooks load ready data for one district, Vasilyevsky Island in Saint Petersburg, with one function:

.. code-block:: python

   from objectnat import get_graph_isochrones, load_example

   graph = load_example("graph")  # iduedu.UrbanGraph: walking and public transport
   schools = load_example("services")
   isochrones = get_graph_isochrones(graph, origins=schools, weight_value_cutoff=10)  # minutes

``pip install "objectnat[examples]"`` installs the packages needed to read the data and draw the maps.

.. autofunction:: objectnat.load_example

.. toctree::
   :hidden:
   :maxdepth: 1

   district_passport
   isochrones
   coverage
   timetable
   calculate_od_matrix
   provision
   visibility
   viewshed
   noise
   insolation
   ecological_network
