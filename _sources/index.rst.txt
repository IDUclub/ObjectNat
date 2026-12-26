:layout: landing

.. meta::
   :title: ObjectNat: isochrones, service provision, visibility, noise and sunlight analysis of cities in Python
   :description: Open-source Python library for urban spatial analysis with GeoPandas: isochrones and coverage on street and public transport networks, service provision, isovists and viewsheds, noise maps, sunlight hours on the ground and facades.

.. toctree::
   :hidden:

   start
   methods/inputs

.. toctree::
   :hidden:
   :caption: Accessibility

   methods/isochrones
   methods/coverage
   methods/timetable
   methods/needs
   methods/provision

.. toctree::
   :hidden:
   :caption: Environment

   methods/visibility
   methods/noise
   methods/insolation
   methods/air

.. toctree::
   :hidden:
   :caption: Nature

   methods/ecology
   methods/water

.. toctree::
   :hidden:
   :caption: Tools

   methods/rasters
   methods/vectorize
   methods/skeleton

.. toctree::
   :hidden:

   methods/examples/index

.. toctree::
   :hidden:
   :caption: Versions

   upgrading
   renamed

.. rst-class:: home

City analysis, building by building
===================================

.. container:: home-intro

   ObjectNat is a Python library for GeoPandas users. Give it buildings and a street graph, get maps and tables back.

   .. rst-class:: home-links

   :doc:`Get started <start>` :doc:`Example notebooks <methods/examples/index>`

.. The maps are drawn by docs/home_maps.py, the layout is in docs/_static/home.css.

.. tab-set::
   :class: home-questions

   .. tab-item:: How far can you walk in 12 minutes?

      .. image:: home/walk.webp
         :alt: Walking time from a point among the buildings of a neighbourhood

      .. container:: home-card

         .. rst-class:: home-scale home-scale-walk

         From 0 to 12 minutes on foot from the black point

         .. code-block:: python

            zones = get_stepped_graph_isochrones(
                graph, origins=stop,
                weight_value_cutoff=12, step=2,
            )

         :doc:`How isochrones are built <methods/isochrones>`

   .. tab-item:: Is there a school place for every child?

      .. image:: home/schools.webp
         :alt: Homes coloured by the share of children with a school place, lines lead to the schools

      .. container:: home-card

         .. rst-class:: home-scale home-scale-schools

         From 0 to 100% of children with a place within 10 minutes

         .. code-block:: python

            provision = get_service_provision(
                buildings=buildings,
                services=schools,
                distance_matrix=travel_times,
                threshold=10,
            )

         :doc:`How places are shared <methods/provision>`

   .. tab-item:: How loud are the streets and yards?

      .. image:: home/noise.webp
         :alt: Noise of the main streets among the buildings

      .. container:: home-card

         .. rst-class:: home-scale home-scale-noise

         From 45 to 75 dB, main streets only

         .. code-block:: python

            levels = simulate_noise_grid(
                get_road_noise(streets), buildings,
                target_noise_db=45, cell_size=6,
            )

         :doc:`How sound is simulated <methods/noise>`

   .. tab-item:: How many hours of sun reach the ground?

      .. image:: home/sun.webp
         :alt: Hours of sun on the ground between the buildings

      .. container:: home-card

         .. rst-class:: home-scale home-scale-sun

         From 0 to 14 hours on 22 April

         .. code-block:: python

            hours = get_insolation(
                buildings, "2026-04-22",
                territory=block, cell_size=2,
            )

         :doc:`How sunlight is counted <methods/insolation>`

   .. tab-item:: How much can you see around you?

      .. image:: home/view.webp
         :alt: Share of the surroundings visible from every open place

      .. container:: home-card

         .. rst-class:: home-scale home-scale-view

         From 0 to 30% of the circle within 150 m

         .. code-block:: python

            views = get_isovist_grid(
                buildings, block,
                view_distance=150, cell_size=4,
            )

         :doc:`How visibility is measured <methods/visibility>`

   .. tab-item:: Is it green and quiet around homes?

      .. image:: home/green.webp
         :alt: Streets with noise and places with greenery in view

      .. container:: home-card

         .. rst-class:: home-scale home-scale-green

         From street noise to greenery in view

         .. code-block:: python

            field = get_environment_field(
                block, greenery, buildings, streets,
                trees=trees,
            )

         :doc:`How surroundings are rated <methods/ecology>`

.. container:: home-groups

   .. container:: home-group

      .. rubric:: Accessibility
         :heading-level: 2

      What people can reach on foot and by public transport

      :doc:`Isochrones <methods/isochrones>`
         Area reachable from a point within minutes or metres
      :doc:`Service coverage <methods/coverage>`
         Which school or clinic every place belongs to
      :doc:`Access by time of day <methods/timetable>`
         How access changes with the timetable during the day
      :doc:`Everyday needs <methods/needs>`
         Shops, schools and clinics within a short walk of a home
      :doc:`Service provision <methods/provision>`
         Who gets a place when schools and clinics are full

   .. container:: home-group

      .. rubric:: Environment
         :heading-level: 2

      What people see, hear and breathe next to buildings

      :doc:`Visibility <methods/visibility>`
         What is seen from a point, between buildings and over them
      :doc:`Noise <methods/noise>`
         Sound levels in decibels with echoes and roofs
      :doc:`Sun and daylight <methods/insolation>`
         Hours of sun on the ground and facades, light in windows
      :doc:`Air pollution <methods/air>`
         Exhaust and chimney smoke in the streets

   .. container:: home-group

      .. rubric:: Nature
         :heading-level: 2

      How green areas and water hold together

      :doc:`Ecological network <methods/ecology>`
         Green cores, corridors and the places where they break
      :doc:`Rivers and spills <methods/water>`
         How a spill moves down a river or across a bay

   .. container:: home-group

      .. rubric:: Tools
         :heading-level: 2

      What to do with the results

      :doc:`Rasters <methods/rasters>`
         GeoTIFF files and layers of a web map
      :doc:`Contour lines <methods/vectorize>`
         Isolines, bands of values, slope and aspect
      :doc:`Centre lines <methods/skeleton>`
         Axes and widths of streets and rivers, hipped roofs

.. container:: home-start

   .. container:: home-try

      .. rubric:: Try it on a ready district
         :heading-level: 2

      The example data covers Vasilyevsky Island in Saint Petersburg: buildings, schools, streets and public transport.
      The maps above are made from it.

      .. code-block:: console

         pip install "objectnat[examples]"

   .. code-block:: python

      from objectnat import get_graph_isochrones, load_example

      graph = load_example("graph")  # walking and public transport
      schools = load_example("services")

      zones = get_graph_isochrones(graph, origins=schools, weight_value_cutoff=10)
      zones.explore()

.. container:: home-about

   .. container:: home-column

      .. rubric:: Contacts
         :heading-level: 2

      Issues and pull requests are welcome on `GitHub <https://github.com/IDUclub/ObjectNat>`__; the workflow is described
      in ``CONTRIBUTING.md``.

      - `NCCR <https://actcognitive.org/>`_, National Center for Cognitive Research
      - `IDU <https://idu.itmo.ru/>`_, Institute of Design and Urban Studies
      - `Natalya Chichkova <https://t.me/nancy_nat>`_, project manager
      - `Danila Oleynikov (Donny) <https://t.me/ddonny_dd>`_, lead software engineer

   .. container:: home-column

      .. rubric:: License and citation
         :heading-level: 2

      ObjectNat is distributed under the BSD 3-Clause license (``LICENSE.txt``). To cite it, use the metadata in
      `CITATION.cff <https://github.com/IDUclub/ObjectNat/blob/master/CITATION.cff>`__ (on GitHub, **Cite this repository**
      exports it as APA or BibTeX). Publications describing ObjectNat will be listed here.

      Map data: © OpenStreetMap contributors, ESA WorldCover.
