.. meta::
   :title: Air pollution map of a city from traffic and weather in Python
   :description: Map annual mean NO2 and other pollutants from road traffic and chimneys with GeoPandas: hourly weather, street canyons between buildings, ozone chemistry.

Air pollution
=============

How much of the exhaust of roads and chimneys do people breathe, on average over a year?
:func:`objectnat.get_road_emissions` turns traffic into emissions.
:func:`objectnat.simulate_air_pollution` spreads them with hourly weather and adds what stays between buildings.
The result gives rasters of the concentration, and :meth:`objectnat.AirPollution.to_no2` splits nitrogen oxides into
NO2 and NO.

Example
-------

One street with buildings on both sides and two days of made-up weather. Take a whole year for real maps.

.. code-block:: python

   import geopandas as gpd
   import numpy as np
   import pandas as pd
   from shapely.geometry import LineString, box

   from objectnat import get_road_emissions, simulate_air_pollution

   x, y = 500_000, 6_600_000
   roads = gpd.GeoDataFrame({"aadt": [15_000]}, geometry=[LineString([(x, y), (x + 800, y)])], crs=32636)
   blocks = [box(x + 200, y + side - 8, x + 500, y + side + 8) for side in (-20, 20)]
   buildings = gpd.GeoDataFrame({"height": [18, 18]}, geometry=blocks, crs=32636)
   hours = pd.date_range("2024-05-01", periods=48, freq="h")
   sun = np.maximum(np.sin((hours.hour - 4) / 24 * 2 * np.pi), 0) * 600
   weather = pd.DataFrame(
       {
           "wind_speed": 3.0,
           "wind_direction": np.linspace(180, 300, 48),
           "temperature": 12.0,
           "radiation": sun,
           "cloud_cover": 40.0,
           "mixing_height": 200 + 1.5 * sun,
       },
       index=hours,
   )

   roads = get_road_emissions(roads, vehicles_column="aadt")
   pollution = simulate_air_pollution(roads, weather, buildings=buildings, background=9, cell_size=5)
   no2, no = pollution.to_no2(ozone=60)
   print(pollution.streets[["width", "height", "added"]].describe())
   no2.plot(cmap="YlOrRd")

How it works
------------

**Emissions.** Vehicles a day times what a light and a heavy vehicle emit per kilometre. If there are no counts, typical
traffic of the OpenStreetMap road class is taken. Any other substance works too: put its emission in the ``emission``
column.

**Weather.** Wind, sunlight, clouds and temperature give the friction velocity \ :math:`u_*` and the Obukhov length
\ :math:`L` of every hour [Holtslag1983]_. The wind is carried from open country to 60 m and back down to the rough
surface of the city. Cities cool little at night, so the calm layer over them is weaker: the night cooling is taken as 10%
of that in open country, which fits hourly measurements in Berlin.

**Spread.** The spread with height is solved numerically for each class of stability and mixing height:

.. math::

   u(z) \frac{\partial C}{\partial x} = \frac{\partial}{\partial z} \left( K(z) \frac{\partial C}{\partial z} \right)

Here \ :math:`u(z)` is the wind profile and \ :math:`K(z)` the diffusivity, which falls to zero at the mixing height.
Exhaust starts mixed up to 5 m. Sideways the plume widens with gusts and convection, and in a weak wind it meanders in
all directions. All hours are averaged into one map around a source, and that map is applied to every source.

**Streets.** Where buildings stand on both sides within 40 m of a road, the exhaust of the street leaves only through the
roof level, as in the SIRANE model [Soulhac2011]_, and with the wind along the street to the next crossing:

.. math::

   \Delta C = \frac{q}{W \left( 0.29\,u_* + 1.28\,u_* H / 100 \right)}

Here \ :math:`q` is the emission per metre of all roads between the buildings, \ :math:`W` is the street width and
\ :math:`H` is the mean height of the buildings, in metres. Where a side has gaps, the result is multiplied by its built
share. Where a side has gaps, the result is multiplied by its built
share. Where a side has gaps, the result is multiplied by its built
share. Where a side has gaps, the result is multiplied by its built
share. Where a side has gaps, the result is multiplied by its built
share.

**NO2.** Exhaust is mostly NO. It turns into NO2 with ozone, and sunlight reverses it. The reaction gets the mean time
since the exhaust was emitted [During2011]_ and the ozone, sunlight and dilution of every hour, because calm hours use up
the ozone. The photolysis rate follows [Trebs2009]_.

Checks
------

- In the Prairie Grass field experiment of 1956 [Barad1958]_ the calculated concentrations are 3.5% lower on average, and
  93% of them are within a factor of two. One constant, the turbulent Schmidt number of 0.8, was chosen on these data.
- In Berlin in 2023, with counted traffic and 18 stations, NO2 differs from the measured annual mean by 4.2 µg/m³ (root
  mean square) with a correlation of 0.89. It is 12% too low on average. The night cooling and the street formula were chosen
  with these stations, so this is not an independent check.
- In Saint Petersburg in 2020, with traffic by road class scaled to official totals, the correlation over 23 stations is
  0.76, but the level of NO2 is 38% too low. NO is more than four times too low.

Limitations
-----------

- Emissions are the largest source of error. Traffic by road class shows where the busy roads are, not the level: compare
  the total with an inventory. Heating, railways, ships and building sites are missing unless you add them as sources.
- The result is the mean of the whole period. Short peaks, single days and accidents need other models.
- The ground is flat and buildings do not steer the wind. Yards get the concentration of the surroundings.
- Particles of tyres, brakes and road dust are not in the emission factors.
- Next to a road the result depends on the cell: a 20 m cell blurs the first 40 m.
- This is not a regulatory calculation and does not replace one.

API
---

.. autofunction:: objectnat.get_road_emissions

.. autofunction:: objectnat.simulate_air_pollution

.. autoclass:: objectnat.AirPollution
   :members: to_no2

References
----------

.. [Barad1958] Barad, M. L. (ed.) (1958). Project Prairie Grass, a field program in diffusion. Geophysical Research
   Papers 59. `Data and discussion <https://www.harmo.org/jsirwin/PrairieGrassDiscussion.html>`__.
.. [During2011] Düring, I., Bächlin, W., Ketzel, M., Baum, A., Friedrich, U., and Wurzler, S. (2011).
   `A new simplified NO/NO2 conversion model under consideration of direct NO2-emissions
   <https://doi.org/10.1127/0941-2948/2011/0491>`__. Meteorologische Zeitschrift, 20(1), 67–73.
.. [Holtslag1983] Holtslag, A. A. M., and van Ulden, A. P. (1983). A simple scheme for daytime estimates of the surface
   fluxes from routine weather data. Journal of Climate and Applied Meteorology, 22(4), 517–529.
.. [Soulhac2011] Soulhac, L., Salizzoni, P., Cierco, F.-X., and Perkins, R. (2011).
   `The model SIRANE for atmospheric urban pollutant dispersion; part I, presentation of the model
   <https://doi.org/10.1016/j.atmosenv.2011.07.008>`__. Atmospheric Environment, 45(39), 7379–7395.
.. [Trebs2009] Trebs, I., et al. (2009). `Relationship between the NO2 photolysis frequency and the solar global
   irradiance <https://doi.org/10.5194/amt-2-725-2009>`__. Atmospheric Measurement Techniques, 2, 725–739.
