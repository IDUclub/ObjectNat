.. meta::
   :title: 15-minute city analysis in Python: everyday needs near every home
   :description: Find which shops, schools, clinics, parks and stops every building has within a 10 or 15-minute walk, which everyday needs are missing and how long it takes to have the full set.

Everyday needs
==============

Overview
--------

In a 15-minute city everything needed day to day is a short walk from home. :func:`objectnat.get_everyday_needs`
checks this for every building: it takes places sorted into categories (groceries, education, health, parks, stops
and so on), finds the way to the nearest place of each category on an ``iduedu.UrbanGraph`` and says how many needs
are met within a limit, which ones are missing and how long it takes to have them all.

The function answers whether something is near, not whether there is room for everyone. Capacity is the subject of
:doc:`provision`; the number of places to choose from is counted by :func:`objectnat.get_cumulative_opportunities`.

Method
------

**Search.** For every category one search runs on the reversed graph from all its places at once and gives every
building the cost of the trip to the nearest of them. The time of the calculation depends on the number of categories and
the size of the graph, not on the number of buildings.

**Places.** Points are attached to the nearest graph node; on walk and intermodal graphs only nodes of walkable edges
are used. A polygon, such as a park or a campus, can be entered from every node within ``entrance_distance`` of it, so
a home next to a large park is not sent to its centre.

**Full set.** ``to_all_needs`` is the cost at which the last need is met, ``last_need`` names it. A place that has
eight needs of nine next door and the ninth 25 minutes away has a full set in 25 minutes.

**Public transport.** On an intermodal graph the trips include public transport. With a timetable, ``arrival_time``,
``stat``, ``max_transfers``, ``opens_column`` and ``closes_column`` work as in :doc:`timetable`.

.. autofunction:: objectnat.get_everyday_needs

Example
-------

.. code-block:: python

    from objectnat import get_everyday_needs, load_example

    graph, buildings, places = load_example("graph"), load_example("buildings"), load_example("places")
    homes = buildings[buildings["is_living"].astype(bool)]

    needs = get_everyday_needs(graph, origins=homes, places=places, limits=(10, 15))

    needs.plot("needs_within_10", cmap="RdYlGn", legend=True)
    needs["last_need"].value_counts()       # what is usually the last to be found
    needs[needs["to_education"] > 15]       # homes without a school or kindergarten nearby

Limitations
-----------

- A place missing from the data looks like a missing need. OpenStreetMap knows shops and cafes of big cities well
  and those of small towns worse.
- Which categories make up the set and what belongs to them is the choice of the user; the result depends on it.
- The way from the building to its graph node is not included.
- All places of a category are equal: size, price and quality are not considered.
