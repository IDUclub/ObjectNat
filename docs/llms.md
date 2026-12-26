# ObjectNat

> ObjectNat is an open-source Python library for spatial analysis of cities on GeoPandas GeoDataFrames: isochrones and coverage zones on walk, drive and public transport networks, service provision with limited capacity, visibility (isovists, viewsheds), noise maps, sunlight hours on the ground and on facades, ecological networks, air pollution from traffic and spills in rivers and open water. The heavy parts run in a compiled Rust extension.

Current version: {version}. Install: `pip install objectnat` (Python 3.11–3.14; Linux, macOS, Windows; wheels need no compiler). License: BSD-3-Clause.

Notes for writing code:

- Import every function from the top level: `from objectnat import get_graph_isochrones`.
- Inputs and outputs are GeoDataFrames with a CRS. Distances are metres, times are minutes, sound levels are dB.
- Graph methods take an `iduedu.UrbanGraph` as the first argument, not a NetworkX graph. Build it with IduEdu (installed with ObjectNat): `iduedu.get_walk_graph`, `get_drive_graph` or `get_intermodal_graph` (OpenStreetMap), `get_gtfs_public_transport_graph` (GTFS). All other arguments of graph methods are keyword-only.
- `territory` is where to calculate, `mask` cuts the result, `cell_size` is the grid step. Both areas take a GeoDataFrame, a GeoSeries or a shapely geometry.
- Building heights are read from the column `height` (metres), else `building:levels`; other columns go through `get_building_heights` first. Terrain is a `Raster` (`Raster.from_file("dem.tif")`), a path or polygons with `height`.
- Arguments of 3.x such as `gdf_origins`, `area`, `grid_step`, `point_from` and `height_column` have new names since 4.0. See [upgrading](https://iduclub.github.io/ObjectNat/upgrading.html).
- Names from versions before 2.0, such as `get_accessibility_isochrones`, `get_visibility_accurate` and `get_clusters_polygon`, no longer exist. See [functions of older versions](https://iduclub.github.io/ObjectNat/renamed.html).

## Tasks and functions

| Task | Function |
|---|---|
| Area reachable within a time or distance (isochrone) by foot, car or public transport | `get_graph_isochrones` |
| Isochrone split into time or distance bands | `get_stepped_graph_isochrones` |
| Travel time to every place as a smooth raster, without bands | `get_isochrone_raster` |
| How an isochrone changes over the day on a timetable | `get_isochrone_profile` |
| Number of schools, jobs or shops reachable from every building | `get_cumulative_opportunities` |
| Everyday needs met within 10 or 15 minutes of every building, missing ones (15-minute city) | `get_everyday_needs` |
| Zones served by each facility along the network, without overlaps | `get_graph_coverage`, `get_stepped_graph_coverage` |
| Time to the nearest facility as a smooth raster | `get_coverage_raster` (returns `CoverageRaster`) |
| Service zones by straight-line radius, without a graph | `get_radius_coverage` |
| Demand of buildings allocated to services with limited capacity | `get_service_provision`, `ProvisionResult` |
| Provision as tables and lines on a map | `get_provision_buildings`, `get_provision_services`, `get_provision_links` |
| Provision with a shorter threshold or for a part of the area | `recalculate_links`, `clip_provision` |
| Visibility polygon (isovist) of an observer among buildings | `get_visibility` |
| Isovist metrics over an area (openness, compactness, occlusivity) | `get_isovist_grid` |
| Viewshed over building heights and terrain (2.5D) | `get_viewshed` |
| How many observers see each place | `get_visibility_catchment`, `get_viewshed_catchment` |
| Observer points along streets | `get_observer_points` |
| Noise levels of streets by OpenStreetMap road class, as sources of a noise map | `get_road_noise` |
| Noise map around roads and point sources with reflections, diffraction, vegetation, building heights and terrain | `simulate_noise_grid` |
| Hours of direct sunlight on the ground (insolation, shadows) | `get_insolation` |
| Hours of direct sunlight on facades, floor by floor | `get_facade_insolation` |
| Daylight at windows: share of sky seen (vertical sky component), distance to the building opposite | `get_facade_daylight` |
| Shade of trees without measurements: size, season, light through crowns | `TreeSettings` |
| Building heights in metres from height or storeys columns, OpenStreetMap text included | `get_building_heights` |
| Ecological network of a region, city or district: green cores, corridors and their breaks | `get_ecological_network`, `EcologicalNetwork`, `NetworkScale` |
| Greenery in view against traffic noise at street level | `get_environment_field`, `EnvironmentField` |
| Housing in poor surroundings, by home and by district, with the cause | `get_housing_environment`, `get_problem_areas` |
| River discharge, width, depth and speed from mapped waterways, runoff and optional gauges | `get_water_network`, `WaterNetwork` |
| Spill arrival times, peak concentrations and mass balance in rivers, lakes and coastal waters | `simulate_spill`, `SpillResult`, `OpenWaterSpill` |
| Emissions of roads from traffic counts or OpenStreetMap road classes | `get_road_emissions` |
| Mean air pollution (NO2, NOx or any emitted substance) from roads and chimneys, with street canyons | `simulate_air_pollution`, `AirPollution` |
| Sample data to try any function: buildings, schools, places of everyday needs, trees, a street and transit graph | `load_example` |
| Grid result to GeoTIFF, matplotlib or a web map; reading terrain and land cover from GeoTIFF | `rasterize`, `Raster` |
| Contour lines of a raster or scattered measurements | `get_isolines` |
| Filled bands of raster or scattered values | `get_isopolygons` |
| Exact cell outlines by raster class | `get_class_polygons` |
| Terrain slope and downhill aspect | `get_slope_aspect` |
| Centre lines and widths of street polygons, hipped roofs | `get_straight_skeleton` |

## Methods

{methods}

## Example notebooks

{examples}

## More

- [All method pages, signatures and docstrings in one file](https://iduclub.github.io/ObjectNat/llms-full.txt)
- [Functions of older versions](https://iduclub.github.io/ObjectNat/renamed.html): old names and their replacements
- [Upgrading to 3.0](https://iduclub.github.io/ObjectNat/upgrading.html)
- [Source code](https://github.com/IDUclub/ObjectNat)
- [PyPI](https://pypi.org/project/objectnat/)
- [IduEdu](https://github.com/IDUclub/IduEdu): street and public transport graphs for ObjectNat
