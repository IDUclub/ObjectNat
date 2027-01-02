.. meta::
   :title: ObjectNat functions of older versions and their replacements
   :description: get_accessibility_isochrones, get_visibility_accurate, get_clusters_polygon, simulate_noise and other old ObjectNat names, and the functions that replace them.

Functions of older versions
===========================

Articles, search results and answers of AI assistants still mention functions of older versions. The table
lists the names that no longer exist and what to call instead. Renamed arguments of 3.x and other changes are described
in :doc:`upgrading`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Old name
     - Use instead
   * - ``get_accessibility_isochrones``
     - :func:`~objectnat.get_graph_isochrones`
   * - ``get_accessibility_isochrone_stepped``
     - :func:`~objectnat.get_stepped_graph_isochrones`
   * - ``get_isochrone_zone_coverage``
     - :func:`~objectnat.get_graph_coverage`
   * - ``get_radius_zone_coverage``
     - :func:`~objectnat.get_radius_coverage`
   * - ``simulate_noise``
     - :func:`~objectnat.simulate_noise_grid`
   * - ``calculate_simplified_noise_frame``
     - :func:`~objectnat.simulate_noise_grid`: exact levels, and faster for point sources
   * - ``get_visibility_accurate``, ``get_visibilities_from_points``
     - :func:`~objectnat.get_visibility`: always exact, takes one or many observers
   * - ``calculate_visibility_catchment_area``
     - :func:`~objectnat.get_visibility_catchment`
   * - ``get_provision``
     - :func:`~objectnat.get_service_provision`
   * - ``get_adjacency_matrix``
     - ``iduedu.od_matrix``, see :doc:`methods/examples/calculate_od_matrix`
   * - ``get_intermodal_graph_from_osm``
     - ``iduedu.get_intermodal_graph``
   * - ``gdf_to_graph``, ``graph_to_gdf``
     - ``iduedu.gdf2graph``, ``iduedu.graph2gdf``
   * - ``get_clusters_polygon``, ``get_balanced_buildings``, ``get_demands``, ``download_buildings``
     - Removed without a replacement in ObjectNat

Other changes since 1.x
-----------------------

- Graph methods take an ``iduedu.UrbanGraph`` as the first argument instead of a NetworkX graph, and all other
  arguments are keyword-only.
- Arguments of isochrones and coverage are renamed: ``points`` and ``point`` to ``origins``, ``gdf_to`` to
  ``destinations``, ``weight_value`` to ``weight_value_cutoff``, ``isochrone_type`` and ``step_type`` to
  ``geometry_type``.
- Isochrones are returned as one GeoDataFrame, without the tables of public transport stops and routes.
- :func:`~objectnat.get_service_provision` returns a :class:`~objectnat.ProvisionResult`; the tables are built with
  :func:`~objectnat.get_provision_buildings`, :func:`~objectnat.get_provision_services` and
  :func:`~objectnat.get_provision_links`.
