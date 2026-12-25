.. meta::
   :title: River discharge and spill simulation in rivers, lakes and coastal waters in Python
   :description: Estimate river discharge from OpenStreetMap and runoff. Simulate a spill in rivers, lakes and coastal waters, and map arrival times and peak concentrations.

Water network and spills
========================

Where could a spill travel, when could it arrive, and how high could concentrations get?
:func:`objectnat.get_water_network` estimates river flow from mapped waterways and water polygons.
:func:`objectnat.simulate_spill` takes one or more release points and returns arrival times, peak concentrations
and a mass balance. It can also save concentration maps at selected times.

Example
-------

This example releases 100 kg into a synthetic river with a mean discharge of 12 m³/s.

.. code-block:: python

   import geopandas as gpd
   from shapely.geometry import LineString, Point

   from objectnat import get_water_network, simulate_spill

   start = (500_000, 6_600_000)
   end = (510_000, 6_600_000)
   rivers = gpd.GeoDataFrame({"width": [12]}, geometry=[LineString([start, end])], crs=32636)
   water = gpd.GeoDataFrame(geometry=[], crs=rivers.crs)
   gauges = gpd.GeoDataFrame({"discharge": [12]}, geometry=[Point(start)], crs=rivers.crs)
   spills = gpd.GeoDataFrame({"mass": [100]}, geometry=[Point(start)], crs=rivers.crs)

   network = get_water_network(rivers, water, runoff=0, gauges=gauges)
   result = simulate_spill(network, spills, duration=10)
   print(result.reaches[["arrival_time", "peak"]].tail())
   print(result.balance)

How it works
------------

**Discharge.** Each reach receives runoff from the land grid cells nearest to it, up to 6 km away. Their total area
times the runoff rate gives the local inflow. A network of hydraulic resistances sends water towards the outlets,
favouring the direction of OpenStreetMap lines. Optional gauge readings correct the flow in input order.

**River hydraulics.** The model measures width across water polygons where possible, then uses width tags or an
estimate if no mapped width is available. It estimates the lowland slope from discharge, derives depth from
Manning's equation with empirical lower bounds, and divides discharge by cross-sectional area to obtain speed.
Longitudinal dispersion follows Fischer et al. (1979) [Fischer1979]_. Published comparisons indicate that estimates
from this formula can differ from measurements by a factor of 4 to 6.

.. math::

   K = \frac{0.011 U^2 W^2}{H u_*}

Here \ :math:`K` is dispersion in m²/s, \ :math:`U` is mean flow speed, \ :math:`W` is width,
\ :math:`H` is depth and \ :math:`u_*` is shear velocity.

**Open water.** Wind, tributary inflows and the Earth's rotation drive steady, depth-averaged currents.
Horizontal mixing follows Lawrence et al. (1995) [Lawrence1995]_.

.. math::

   K = 0.00032\,\ell^{1.1}

Here \ :math:`\ell` is the mixing length in metres, set to ten times the open-water cell width.
A floating film also drifts downwind at 3% of the wind speed.

**Transport.** Rivers and open water share one transport scheme of second order in space and time.
The mass balance closes to numerical precision. The released mass is the sum of what remains in the model,
what has decayed and what has left the domain.

Checks
------

Against exact solutions, the error was about 0.5% for transport in an idealized Neva-like river with 250 m cells
and 0.2% for a wind-driven gyre in a long basin. In a separate check against seven known mean discharges in
Leningrad Oblast, estimates made without
gauges were 11% lower on average; the largest difference was 21%.

Limitations
-----------

- Flow represents the annual mean. Floods, ice, tides, locks and dams are excluded.
- The same wind applies everywhere for the whole simulation. Open water has a mixed upper layer with no
  stratification. Lake depth is a rough estimate based on area if ``mean_depth`` is missing.
- Map the whole catchment, including parts outside administrative boundaries. Coastlines must reach the edge of the
  territory.
- The model smooths concentration peaks in small streams. It does not model oil evaporation, sinking or chemical
  reactions beyond decay specified by a half-life.
- A canal across a watershed can take water from one river to another, depending on small details of the map:
  check such rivers and give them a gauge.
- Emergency decisions require calibration against local measurements.

API
---

.. autofunction:: objectnat.get_water_network

.. autoclass:: objectnat.WaterNetwork
   :no-members:

.. autofunction:: objectnat.simulate_spill

.. autoclass:: objectnat.SpillResult
   :members: at

.. autoclass:: objectnat.OpenWaterSpill
   :no-members:

References
----------

.. [Fischer1979] Fischer, H. B., List, E. J., Koh, R. C. Y., Imberger, J., and Brooks, N. H. (1979).
   `Mixing in Inland and Coastal Waters <https://doi.org/10.1016/C2009-0-22051-4>`__. Academic Press.
.. [Lawrence1995] Lawrence, G. A., Ashley, K. I., Yonemitsu, N., and Ellis, J. R. (1995).
   `Natural dispersion in a small lake <https://doi.org/10.4319/lo.1995.40.8.1519>`__.
   Limnology and Oceanography, 40(8), 1519–1526.
