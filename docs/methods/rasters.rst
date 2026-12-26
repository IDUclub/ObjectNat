.. meta::
   :title: Grid results as GeoTIFF files, plots and web maps in Python
   :description: Turn point grids of sunlight hours, noise levels, visibility counts and isovist metrics into rasters with rasterize: matplotlib plots, GeoTIFF files and folium web maps.

Rasters
=======

Overview
--------

Several methods compute several values for every cell of a regular grid and return the cells as points with columns:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Function
     - Points returned with
     - Columns and the value of a cell
   * - :func:`objectnat.get_insolation`
     - always
     - ``sun_hours``, ``min_sun_hours``, ``max_continuous_hours``: direct sun at the receiver, hours per day
   * - :func:`objectnat.simulate_noise_grid`
     - ``output="receivers"`` or ``"both"``
     - ``noise_level``: sound level at the receiver, dB
   * - :func:`objectnat.get_visibility_catchment`, :func:`objectnat.get_viewshed_catchment`
     - always
     - ``count``: the number of observers that see the cell (``weight``: the sum of their weights)
   * - :func:`objectnat.get_isovist_grid`
     - always
     - isovist metrics of an observer standing in the cell: ``visible_share`` (share of the view disc),
       ``compactness``, ``occlusivity`` (m), ``drift`` (m), ...

Air pollution, spills, the environment field, :func:`objectnat.get_isochrone_raster` and
:func:`objectnat.get_coverage_raster` have one value per cell, so they are :class:`objectnat.Raster` objects at once and
need no conversion.

For noise, ``output="receivers"`` skips the level bands, which is faster when only the values are needed.

:func:`objectnat.rasterize` turns one column of such points into a :class:`objectnat.Raster`: a 2-D array with an
affine transform and a CRS. A raster shows a continuous quantity cell by cell, without the class bounds of the zone
polygons, and it can be drawn with matplotlib, written to a GeoTIFF file or shown on a folium web map.

Method
------

The grid methods record their grid in the ``attrs`` of the returned points: the local metric CRS of the
calculation (a UTM zone), the cell size and the position of one cell centre. :func:`objectnat.rasterize` reprojects
the points to that CRS, assigns every point to its cell and fills cells without a point (buildings, cells below
``target_noise_db``, cells seen by nobody) with ``NaN``. The raster reproduces the calculation grid exactly, in
whatever CRS the points were returned, and also after rows were filtered. Points without the record, for example
read from a file, require ``cell_size``; they are then placed in their own projected CRS or in an estimated UTM zone.

:class:`objectnat.Raster` is the tuple ``(values, transform, crs)``. ``values`` has the northern row first;
``transform`` contains the affine coefficients ``(a, b, c, d, e, f)`` in the order of rasterio and GDAL. It is also
the format of ``terrain`` arguments, so a raster can be passed back as terrain. ``Raster.from_file`` reads a GeoTIFF or a
part of it, ``Raster.from_polygons`` draws polygons with values, and ``to_crs`` interpolates to another CRS.

- ``plot(ax, **imshow_kwargs)`` draws it with ``imshow`` in the raster CRS. Other layers on the same axes must be
  reprojected to ``raster.crs``.
- ``to_geotiff(path)`` writes a float32 GeoTIFF (requires ``rasterio``).
- ``to_folium(cmap=..., vmin=..., vmax=..., opacity=...)`` returns a ``folium.raster_layers.ImageOverlay``. Web
  maps draw images in Web Mercator, so the grid is resampled to a Mercator grid with about the same number of cells
  (nearest cell) and coloured with a matplotlib colormap; cells without a value are transparent. The overlay can
  be added to any folium map, including the maps of ``GeoDataFrame.explore()`` (requires ``folium`` and
  ``matplotlib``).
- ``explore(m=None, cmap=..., vmin=..., vmax=..., name=...)`` does the same on a new map (or on ``m``) and adds a
  colour bar, like ``GeoDataFrame.explore()``.

.. code-block:: python

   from objectnat import get_insolation, rasterize

   receivers = get_insolation(buildings, "2026-03-21", territory=territory)
   sun = rasterize(receivers, "sun_hours")

   image = sun.plot(cmap="inferno", vmin=0, vmax=14)          # matplotlib
   sun.to_geotiff("sun_hours_2026-03-21.tif")                 # GIS
   sun.explore(cmap="inferno", vmin=0, vmax=14, name="sun hours")   # web map with a colour bar
   m = buildings.explore(color="grey")                               # or on top of another map
   sun.explore(m, cmap="inferno", vmin=0, vmax=14, name="sun hours")

.. autofunction:: objectnat.rasterize

.. autoclass:: objectnat.Raster
   :members: from_file, from_polygons, to_crs, cell_size, bounds, extent, plot, explore, to_folium, to_geotiff

Limitations
-----------

- A raster has the resolution of the calculation grid; finer rasters require a smaller ``cell_size`` in the
  calculation itself.
- ``to_folium`` embeds the image in the map as a PNG, so very large rasters produce large HTML files; for large
  areas, write a GeoTIFF and serve it as tiles.
- Points without grid ``attrs`` must lie on a regular grid of the given ``cell_size``.

Example notebooks
-----------------

:doc:`examples/insolation` (sun hours as rasters and on a web map), :doc:`examples/noise` (receiver levels),
:doc:`examples/visibility` (isovist field, 2D catchment raster) and :doc:`examples/viewshed` (2.5D catchment
raster).
