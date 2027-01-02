.. meta::
   :title: Upgrading to ObjectNat 4.0 and 3.0
   :description: New names of arguments in ObjectNat 4.0, one rule for building heights, removed noise functions, changed defaults and results, and what changed between 2.x and 3.0.

Upgrading
=========

Upgrading to 4.0
----------------

In ObjectNat 4.0 the same thing has the same name in every function, and tables are read by one set of rules
(:doc:`methods/inputs`). Old argument names still work with a ``FutureWarning`` that tells the new one; they
stop working in 5.0. Changed results and columns give no warning, so check the second table first.

Changed names
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 30 36

   * - In 3.x
     - In 4.0
     - Functions
   * - ``gdf_origins``, ``gdf_from``
     - ``origins``
     - isochrones, :func:`~objectnat.get_cumulative_opportunities`
   * - ``gdf_destinations``, ``gdf_from``
     - ``destinations``
     - coverage, :func:`~objectnat.get_radius_coverage`
   * - ``gdf_opportunities``
     - ``opportunities``
     - :func:`~objectnat.get_cumulative_opportunities`
   * - ``zone``, ``selection_zone``
     - ``mask``
     - isochrones, coverage, :func:`~objectnat.clip_provision`
   * - ``area``
     - ``territory``
     - insolation, :func:`~objectnat.get_isovist_grid`
   * - ``grid_step``
     - ``cell_size``
     - :func:`~objectnat.get_insolation`, :func:`~objectnat.simulate_noise_grid`
   * - ``point_from``
     - ``observers``
     - :func:`~objectnat.get_visibility`, :func:`~objectnat.get_viewshed`
   * - column ``visibility_distance``
     - column ``view_distance``
     - visibility and viewsheds
   * - ``source_points``, ``source_position_buffer_r``, ``standard_absorb_ratio``, ``reflection_n``
     - ``sources``, ``source_clearance``, ``default_absorb_ratio``, ``reflections``
     - :func:`~objectnat.simulate_noise_grid`
   * - ``height_column``, ``storeys_column``, ``storey_height``
     - ``buildings=get_building_heights(buildings, ...)``
     - insolation, viewsheds, noise
   * - ``terrain_height_column``, ``terrain_cell``
     - ``terrain=Raster.from_polygons(terrain, column, cell_size=...)``
     - insolation, viewsheds, noise
   * - ``tree_height``, ``tree_crown_diameter``, ``leaf_on``, ``sunlit_threshold`` and other tree arguments
     - ``tree_settings=TreeSettings(...)``
     - insolation
   * - ``buildings_gdf``, ``services_gdf``
     - ``buildings``, ``services``
     - tables of provision
   * - ``buildings_demand_column``, ``services_capacity_column``
     - ``demand_column``, ``capacity_column``
     - :func:`~objectnat.get_service_provision`
   * - ``new_max_dist``
     - ``threshold``
     - :func:`~objectnat.recalculate_links`
   * - ``gdf``
     - ``polygons``
     - :func:`~objectnat.get_straight_skeleton`
   * - ``geometry_type=None``
     - ``geometry_type="voronoi"``
     - coverage and stepped isochrones

Changed results
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Change
     - Effect
     - To keep the result of 3.x
   * - One rule for building heights
     - Buildings without ``height`` and ``building:levels`` are 9 m high; they were left out of sunlight and viewsheds.
       Storeys from ``building:levels`` and text such as ``"15 m"`` count
     - ``default_height=None``
   * - Noise reads building heights
     - Sound goes over the roofs of all buildings; before, heights acted only when their column was named
     - ``default_height=None`` and no height columns
   * - Trees in noise
     - Points and lines attenuate sound; they were ignored
     - Pass only polygons as ``trees``
   * - Column of travel cost
     - ``dist`` is called ``time_min`` or ``length_meter``, like the weight
     - Rename the column
   * - :func:`~objectnat.get_stepped_graph_coverage`
     - Voronoi cells by default, as in :func:`~objectnat.get_graph_coverage`
     - ``geometry_type="radius"``
   * - :func:`~objectnat.get_environment_field`
     - Buildings without storeys have 3 of them, not 4
     - ``default_storeys=4``
   * - ``simulate_noise``, ``calculate_simplified_noise_frame``
     - Removed. The simplified frame took a road for a row of separate points and made it far too quiet
     - :func:`~objectnat.simulate_noise_grid`; ``reflections=0, diffraction=False`` makes it fast
   * - Empty tables
     - Insolation, visibility and viewsheds return an empty table with all columns and the CRS; they raised ``ValueError``
     - Check ``result.empty``
   * - ``buffer_factor`` of :func:`~objectnat.get_graph_coverage`
     - Had no effect; a warning until 5.0
     - Remove the argument

What is new
~~~~~~~~~~~

- :doc:`methods/water`: discharge of rivers from the map (:func:`~objectnat.get_water_network`) and spills in rivers, lakes
  and coastal waters (:func:`~objectnat.simulate_spill`).
- :doc:`methods/air`: exhaust of roads (:func:`~objectnat.get_road_emissions`) and its mean concentration between buildings
  (:func:`~objectnat.simulate_air_pollution`).
- :func:`~objectnat.get_isochrone_raster` and :func:`~objectnat.get_coverage_raster`: travel time as a smooth raster without
  bands, around buildings and water (:ref:`smooth-isochrones`).
- :doc:`methods/vectorize`: contour lines, value bands, outlines of classes, slope and aspect.
- :doc:`methods/inputs`: :func:`~objectnat.get_building_heights`, ``Raster.from_file``, noise of streets by their class
  (:func:`~objectnat.get_road_noise`), where to get weather and typical values of arguments.
- :func:`~objectnat.simulate_noise_grid` calculates a ``territory`` instead of everything within reach of the sources.
- Any polygon argument takes a GeoDataFrame, a GeoSeries or a shapely geometry; terrain may be in degrees.
- The log warns about places farther than 500 m from the network, which used to be moved to it in silence.

.. _upgrading-3:

Upgrading to 3.0
----------------

ObjectNat 3.0 runs its computationally intensive parts in a compiled Rust engine, ``objectnat._rust``, and adds
2.5D and grid methods on top of it. No function is removed or renamed, but the parameters of the former Python
implementations are removed, some results differ and installing from source needs a Rust toolchain. Release 2.2.0
already has the new engine and still accepts the removed parameters with a warning, so this page applies to
upgrades from any 2.x release.

What changes for code of 2.x
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Change
     - Effect
     - What to do
   * - Radius isochrones and coverage follow the network
     - With ``geometry_type="radius"`` every reachable node is buffered by its remaining budget, but by no more
       than ``off_network_distance`` (default 150 m), so the area no longer grows into a straight-line circle
       around the start
     - ``off_network_distance=None`` keeps the 2.x shape
   * - :func:`~objectnat.get_visibility` has one exact method
     - ``method``, ``resolution`` and ``parallel`` are removed: the visibility is always exact and computed in
       parallel threads; ``max_workers`` limits the threads
     - Remove these arguments; ``get_visibility(points, obstacles, 100)`` replaces
       ``get_visibility(points, obstacles, 100, "simple")``
   * - Provision allocation runs in Rust
     - For a given ``seed`` the allocation differs from 2.1, but matches it statistically, and is the same on any
       number of cores; :func:`~objectnat.get_service_provision` also accepts a pandas sparse OD matrix
     - None needed: the model and the signature are unchanged
   * - Noise reflections are deterministic
     - Noise simulation gives the same result on every run
     - None needed
   * - Installation
     - Wheels contain the compiled extension; building from source requires Rust; IduEdu 2.4.2 or newer, 3.x included
     - ``pip install -U objectnat`` installs a wheel, no compiler needed

What was new in 3.0
~~~~~~~~~~~~~~~~~~~

- :doc:`methods/insolation`: direct sun hours on the ground (:func:`~objectnat.get_insolation`) and on facades
  floor by floor (:func:`~objectnat.get_facade_insolation`), among buildings and terrain, for a day or a period.
- :doc:`methods/visibility`: 2.5D viewsheds over building heights and terrain (:func:`~objectnat.get_viewshed`),
  isovist metrics in :func:`~objectnat.get_visibility`, isovist fields on a grid
  (:func:`~objectnat.get_isovist_grid`), catchments of many observers in 2D and 2.5D
  (:func:`~objectnat.get_visibility_catchment`, :func:`~objectnat.get_viewshed_catchment`) and observers along a
  pedestrian graph (:func:`~objectnat.get_observer_points`).
- :doc:`methods/noise`: :func:`~objectnat.simulate_noise_grid`, sound levels on a receiver grid around point, line
  and polygon sources with reflections and diffraction around building corners.
- :doc:`methods/rasters`: :func:`~objectnat.rasterize` and :class:`~objectnat.Raster` turn grid results into
  matplotlib plots, GeoTIFF files and web maps.
- Speed: exact visibility and provision allocation are many times faster (provision on the example data takes
  0.06 s instead of 2.6 s), and isochrones for many origins are faster with the same geometry.
