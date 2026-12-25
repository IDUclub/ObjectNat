.. meta::
   :title: Raster contours, bands, class polygons, slope and aspect in Python
   :description: Trace isolines and value bands from a raster or scattered points, turn raster classes into exact cell outlines, and calculate terrain slope and downhill aspect.

Raster vectorization and terrain
================================

Use :func:`~objectnat.get_isolines` for lines of equal elevation, noise level or another continuous value.
Use :func:`~objectnat.get_isopolygons` to map ranges of the same values as filled bands.
Use :func:`~objectnat.get_class_polygons` for cell outlines of classes such as land cover.
:func:`~objectnat.get_slope_aspect` gives the steepness and downhill direction of terrain.

Example
-------

.. code-block:: python

   import numpy as np
   from objectnat import Raster, get_class_polygons, get_isolines, get_isopolygons, get_slope_aspect

   height = np.array([[108, 110, 112], [104, 106, 108], [100, 102, 104]])
   terrain = Raster(height, (10, 0, 0, 0, -10, 30), "EPSG:32636")

   contours = get_isolines(terrain, step=2)
   bands = get_isopolygons(terrain, levels=[104, 108])
   classes = get_class_polygons(terrain._replace(values=height >= 106))
   slope, aspect = get_slope_aspect(terrain)

How it works
------------

Values sit at cell centres. Marching squares interpolates each crossing along an edge between
centres. In a saddle, the mean of the four values decides which corners the lines separate.
At the raster edge, values extend half a cell. Next to missing cells, interpolation is limited
to the footprint of valid cells. Boundary edges close polygons and are omitted from isolines.

A band covers values greater than or equal to its lower bound and below its upper bound. Each
band is the area at or above the lower bound minus the area at or above the upper bound. With
explicit levels, the first and last bands extend to negative and positive infinity. With a step,
the bounds follow ``base + k * step`` and span the range of the data. A constant surface belongs
to one band and has no isolines.

Class polygons follow the cell edges. The cells of one class can form several separate polygons.
Missing cells leave holes or gaps. A polygon mask can clip any vector result. The minimum
length or area applies to each remaining part.

Slope and aspect use Horn's 3×3 weighted differences with one-sided differences where needed.
Weights are adjusted for missing neighbours. Elevations are in metres, slope is measured from
horizontal and aspect is clockwise from grid north. Flat cells have no aspect.

Inputs and limitations
----------------------

- Raster cells can be rectangular and the transform must have no rotation or shear.
- Point GeoDataFrames with grid metadata are passed through :func:`~objectnat.rasterize`.
  For scattered points, contours and bands are interpolated on Delaunay triangles over the convex hull
  of finite observations. Class polygons need a regular grid.
- Gaussian smoothing changes the raster values before tracing and keeps missing cells missing.
  It is available only on a regular grid.
- Vector results use the CRS of the input. Length and area thresholds use its units.
- :func:`~objectnat.get_slope_aspect` takes terrain in every form that other methods do (:ref:`Terrain <terrain>`)
  and brings terrain in degrees to metres.

API
---

.. autofunction:: objectnat.get_isolines

.. autofunction:: objectnat.get_isopolygons

.. autofunction:: objectnat.get_class_polygons

.. autofunction:: objectnat.get_slope_aspect
