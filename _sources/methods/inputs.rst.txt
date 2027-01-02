.. meta::
   :title: Input data for ObjectNat: buildings, heights, terrain, trees, weather
   :description: What the tables of ObjectNat need and where to get them: building heights from OpenStreetMap tags, terrain from a GeoTIFF, trees, road noise and emissions, hourly weather, typical values.

Input data
==========

The same rules hold for all methods.

Tables
------

Inputs are GeoDataFrames with a CRS. The layers of one call may have different CRS; ObjectNat brings them to metres
itself and returns tables in the CRS of the main input. Rows without a geometry are left out and invalid polygons are
repaired, both with a warning in the log. Input tables are never changed.

- ``territory`` is where a method calculates. ``mask`` is a polygon that cuts the finished result. Both take a
  GeoDataFrame, a GeoSeries or a shapely geometry; the latter is in the CRS of the main table.
- ``cell_size`` is the side of a grid cell in metres.
- ``max_workers`` limits the threads; by default all cores work.

``iduedu.get_osm_features`` downloads layers with OpenStreetMap tags, and :func:`objectnat.load_example` loads ready
data to try the methods.

.. _building-heights:

Building heights
----------------

Sunlight, viewsheds, noise and air pollution read the height of a building from

1. ``height`` in metres;
2. ``building:levels``, the number of storeys, three metres each;
3. ``default_height`` of the method, 9 m unless you change it. The log tells how many buildings got it.

Numbers may be text as in OpenStreetMap: ``"15 m"``, ``"9,5"``. Zero means "unknown". With ``default_height=None``
buildings of unknown height are left out, and in :func:`objectnat.simulate_noise_grid` no sound gets over them.

If the columns are called differently or storeys are higher, prepare the table once:

.. code-block:: python

   from objectnat import get_building_heights, get_insolation

   buildings = get_building_heights(buildings, storeys_column="storeys_count", storey_height=3.2)
   print(buildings["height_source"].value_counts(dropna=False))
   sun = get_insolation(buildings, "2026-03-21")

.. autofunction:: objectnat.get_building_heights

.. _terrain:

Terrain
-------

``terrain`` takes

- a :class:`objectnat.Raster` or the tuple ``(heights, transform, crs)``;
- the path of a GeoTIFF, for example from Copernicus DEM or SRTM (requires ``rasterio``);
- polygons with the column ``height``, such as elevation zones, drawn with 5 m cells.

Terrain in degrees is interpolated to metres. For other columns, other cells or a part of a large file make the raster
yourself:

.. code-block:: python

   from objectnat import Raster

   terrain = Raster.from_file("dem.tif", territory=buildings)       # only the part around the buildings
   terrain = Raster.from_polygons(zones, "elevation", cell_size=2)

Use heights of the bare ground. In a surface model the roofs and trees would count twice.

Land cover
----------

:func:`objectnat.get_ecological_network` and :func:`objectnat.get_environment_field` take a land cover raster with the
classes of `ESA WorldCover <https://esa-worldcover.org/>`__. Its tiles are GeoTIFF files:

.. code-block:: python

   land_cover = Raster.from_file("ESA_WorldCover_10m_2021_v200_N57E030_Map.tif", territory=boundary)

Roads as sources
----------------

Traffic counts are rarely at hand. Two functions estimate the sources from the road classes of OpenStreetMap and use
counts where you have them:

.. code-block:: python

   from objectnat import get_road_emissions, get_road_noise, simulate_noise_grid

   levels = simulate_noise_grid(get_road_noise(roads), buildings)
   exhaust = get_road_emissions(roads, vehicles_column="aadt")

Such sources show where it is loud or polluted, not the exact level.

.. _weather:

Weather
-------

:func:`objectnat.simulate_air_pollution` needs a table with one row per hour, best for a whole year. The ERA5 reanalysis
has all the columns. This example takes them from the `Open-Meteo <https://open-meteo.com/>`__ archive, which is free for
non-commercial use:

.. code-block:: python

   import pandas as pd
   import requests

   names = {
       "wind_speed_10m": "wind_speed",             # m/s, 10 m above open country
       "wind_direction_10m": "wind_direction",     # degrees, where the wind blows from
       "temperature_2m": "temperature",            # °C
       "shortwave_radiation": "radiation",         # sunlight on level ground, W/m²
       "cloud_cover": "cloud_cover",               # %
       "boundary_layer_height": "mixing_height",   # m
   }
   place = {"latitude": 59.94, "longitude": 30.31, "start_date": "2025-01-01", "end_date": "2025-12-31"}
   options = {"hourly": ",".join(names), "wind_speed_unit": "ms", "timezone": "UTC"}
   url = "https://archive-api.open-meteo.com/v1/archive"
   hours = requests.get(url, params=place | options, timeout=60).json()["hourly"]
   weather = pd.DataFrame(hours).rename(columns=names).set_index("time")
   weather.index = pd.to_datetime(weather.index)
   weather = weather.dropna()                      # the archive has gaps

Typical values
--------------

Rough numbers for a first run. Replace them with local data when the level of the result matters.

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - Argument
     - Method
     - Typical values
   * - ``source_noise_db``, dB at 1 m
     - :func:`objectnat.simulate_noise_grid`
     - residential street 55, main street 70-75, motorway 77
   * - ``background``, µg/m³ of NO2
     - :func:`objectnat.simulate_air_pollution`
     - 5-15 outside a large city
   * - ``ozone``, µg/m³
     - :meth:`objectnat.AirPollution.to_no2`
     - 40-60, yearly mean in middle latitudes
   * - ``runoff``, l/s per km²
     - :func:`objectnat.get_water_network`
     - 2-4 in dry steppe, 6-10 on wooded plains, 15-40 in mountains and on rainy coasts
   * - ``ground_absorption``
     - :func:`objectnat.simulate_noise_grid`
     - 0 for asphalt and water, 1 for grass

Messages
--------

Notes about the data go to the log of ObjectNat. ``objectnat.config.change_logger_lvl("ERROR")`` hides them.
