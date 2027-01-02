# CHANGELOG

<!-- version list -->

## v4.1.0 (2027-01-02)

### Chores

- **qgis**: Plugin 0.3.1 is no longer experimental and can be sent without a release
  ([#41](https://github.com/IDUclub/ObjectNat/pull/41),
  [`329a0e0`](https://github.com/IDUclub/ObjectNat/commit/329a0e06085361a7737c11c17f7d199fd1f6fd13))

### Continuous Integration

- Declare the reviewed process start to the QGIS catalogue and scan the plugin before a release
  ([#40](https://github.com/IDUclub/ObjectNat/pull/40),
  [`06fa826`](https://github.com/IDUclub/ObjectNat/commit/06fa826db0f99636c5a3bfe080d522bab2a8bafc))

A run of the workflow by hand can send a blocked version of the plugin again.

### Features

- **noise**: Tolerance_db for noise of whole cities, and less work without it
  ([#42](https://github.com/IDUclub/ObjectNat/pull/42),
  [`fbf6c89`](https://github.com/IDUclub/ObjectNat/commit/fbf6c896efd829e4f61be4d0c969322444331714))

With tolerance_db above 0 far parts of streets are heard as fewer and larger samples. Without it the
  levels stay the same and the calculation does less work.


## v4.0.0 (2026-12-26)

### Features

- One set of input rules, water spills, air pollution, raster vectorization, daylight and everyday
  needs ([#39](https://github.com/IDUclub/ObjectNat/pull/39),
  [`871d55b`](https://github.com/IDUclub/ObjectNat/commit/871d55b5cd7a359dedc448605f3054c0fad5a240))

New methods: river discharge and spills, air pollution of roads, isolines and class polygons from
  rasters, daylight at windows, everyday needs near every building, smooth rasters of isochrones and
  coverage.

All methods share one set of argument names and one set of input rules. The documentation has a new
  theme, main page and grouped menu. New versions of the QGIS plugin go to the QGIS catalogue after
  a release.

BREAKING CHANGE: arguments have the same names in every function, building heights follow one rule,
  and some defaults changed. The old names work with a warning until 5.0; see
  https://iduclub.github.io/ObjectNat/upgrading.html

### Breaking Changes

- Arguments have the same names in every function, building heights follow one rule, and some
  defaults changed. The old names work with a warning until 5.0; see
  https://iduclub.github.io/ObjectNat/upgrading.html


## v3.7.0 (2026-12-24)

### Documentation

- District passport in the colours of the method notebooks, a residential neighbourhood
  ([#37](https://github.com/IDUclub/ObjectNat/pull/37),
  [`08caa92`](https://github.com/IDUclub/ObjectNat/commit/08caa92d73c8a66ed86d7aeaf6ac7f3608eb3483))

The figure uses the colour scales of the provision, insolation and visibility notebooks, red to
  green for noise and four separate colours for the criteria met. The area is mostly residential now
  and includes the buildings that its edge cuts.

### Features

- **ecology**: Ecological network, environment field and problem areas; faster noise grid
  ([#38](https://github.com/IDUclub/ObjectNat/pull/38),
  [`0f50419`](https://github.com/IDUclub/ObjectNat/commit/0f50419693f5fd6d2a37a0dfc8b82f20c836a992))

get_ecological_network finds green cores of a region, city or district, joins them by corridors
  along water, streets and greenery and shows where the corridors are weak or broken.
  get_environment_field compares greenery in view with traffic noise at street level: greenery
  counts in full up to 25 m, then its weight falls with the square of the distance.
  get_housing_environment and get_problem_areas find housing in poor surroundings and the cause.

simulate_noise_grid gives the same levels about 2-4 times faster. IduEdu 3.8 is the lowest supported
  version.


## v3.6.0 (2026-12-23)

### Chores

- **qgis**: Plugin 0.2.0 works in QGIS 4 ([#34](https://github.com/IDUclub/ObjectNat/pull/34),
  [`e2b4a32`](https://github.com/IDUclub/ObjectNat/commit/e2b4a32889d7f73ed64e260c2090a91a932a9697))

Scoped enums that Qt 6 requires, parameterAsStrings instead of the deprecated parameterAsFields, and
  qgisMaximumVersion 4.99. One archive serves QGIS 3 and QGIS 4.

### Documentation

- District passport figure shows what the methods compute and what buildings lack
  ([#35](https://github.com/IDUclub/ObjectNat/pull/35),
  [`679cfd6`](https://github.com/IDUclub/ObjectNat/commit/679cfd6201ca7f1c9d8a45f75ec8fdaca92016c7))

The figure of the district passport shows the layers of the methods, the criteria every building
  meets and two buildings compared.

### Features

- **noise**: Terrain in simulate_noise_grid, less memory on large grids, simulate_noise deprecated
  ([#36](https://github.com/IDUclub/ObjectNat/pull/36),
  [`3b8a533`](https://github.com/IDUclub/ObjectNat/commit/3b8a533353c9319244a0f1ee799efd732cc4aab7))

Sources, receivers and buildings stand on the terrain, and hills are in the way of the direct,
  reflected and diffracted sound. simulate_noise is a deprecated name of simulate_noise_grid; the
  wave-front model is removed. Very large receiver grids log a warning. The documentation shows how
  slopes of the graph enter isochrones, coverage and provision.


## v3.5.0 (2026-12-23)

### Features

- **noise**: Several reflections in simulate_noise_grid, walls near the receiver reflect
  ([#33](https://github.com/IDUclub/ObjectNat/pull/33),
  [`7200d99`](https://github.com/IDUclub/ObjectNat/commit/7200d995d130f507e2b5e893aff2541b174799a3))

- reflection_n: largest number of reflections on one way, 2 by default - a wall reflects when it is
  near the source or near the receiver; before, only walls that the source sees did, so walls of
  yards and walls far from the source were missing and places behind buildings were too quiet -
  walls of a yard reflect sound that came over a roof - samples of several lines on one street are
  joined


## v3.4.0 (2026-12-22)

### Chores

- **qgis**: Qgis plugin with ObjectNat tools in the Processing toolbox
  ([#31](https://github.com/IDUclub/ObjectNat/pull/31),
  [`b210d92`](https://github.com/IDUclub/ObjectNat/commit/b210d92e440738fd15e20827976eca8ce939bb2a))

* feat(qgis): QGIS plugin with ObjectNat tools in the Processing toolbox

Twelve tools: isochrones, coverage, provision, network download, sunlight on the ground and on
  facades, noise, isovists, viewsheds, exposure, openness and centre lines, in English and Russian.
  ObjectNat is installed into a folder of the QGIS profile and runs in a separate process, since
  QGIS ships older numpy, scipy and geopandas.

* feat(qgis): networks from an own .osm.pbf file or a Geofabrik extract

Accessibility tools and Save a network take a source of OpenStreetMap data: an Overpass server, the
  smallest Geofabrik extract that covers the area (downloaded once, continued after an interruption)
  or a file of the user.

* fix(qgis): colours of loaded layers, language of the interface, installer on top

QGIS deletes a tool before it styles the layers, so the post-processors were lost and results came
  out grey. Bands get one legend class each. Texts follow the language of the interface, also with
  --lang. The installer is listed next to the groups of tools.

* chore(qgis): license and changelog in the plugin metadata

* docs(qgis): plugin page with screenshots as its home page

* ci: weekly check on Sunday morning, when machines are free

* ci: time limit for the test matrix

### Features

- Noise over roofs, averaged provision, sun and many noise sources corrected
  ([#32](https://github.com/IDUclub/ObjectNat/pull/32),
  [`54e74ed`](https://github.com/IDUclub/ObjectNat/commit/54e74edefff76472ce504863a081d6c188bf7e2d))

* fix(insolation): turn the sun, facades and OSM roofs to true north

The angle between grid north and true north was applied with the wrong sign.

* fix(noise): levels of many sources summed to the edge

Sources are followed as far as their sum can reach the target level, not only to where each is heard
  alone.

* feat(noise): sound over roofs and from the ground

simulate_noise_grid takes building heights, heights of sources and receivers and ground_absorption.
  A long way round a corner costs its real length.

* feat(provision): runs averages the allocations of several seeds


## v3.3.0 (2026-12-22)

### Features

- Example data in one line, notebooks in Colab, documentation that search and AI assistants can find
  ([#30](https://github.com/IDUclub/ObjectNat/pull/30),
  [`6c6ea66`](https://github.com/IDUclub/ObjectNat/commit/6c6ea66442c5f203981fc153c5ba4e79b7e70e62))

* docs: page descriptions, sitemap, llms.txt and replacements of old function names

Searches describe ObjectNat by its 0.x documentation. A local Sphinx extension adds titles worded as
  tasks, descriptions, Open Graph tags, hreflang links, sitemap.xml, llms.txt with tasks and
  functions, llms-full.txt and redirects from removed pages; the new page renamed.rst maps names of
  0.x and 1.x to current functions.

* docs: page titles from a template, canonical addresses

* feat: load_example, ready data of one district in one line

Buildings, schools, vegetation, an intermodal graph, travel times and the border of Vasilyevsky
  Island are downloaded once from the repository, checked by SHA-256 and cached. The extra
  objectnat[examples] installs the packages that read the data and draw the maps of the notebooks.

* docs(examples): Open in Colab for every notebook and the district passport example

Notebooks load their data with load_example, so they run without a checkout and without a Geofabrik
  extract for the example district. The new notebook describes residential buildings of a
  neighbourhood by schools within reach, school places, transit noise, sun on facades and open
  space.

* fix(provision): sparse travel-time matrices on pandas 3.1

DataFrame.sparse.to_coo of pandas 3.1 refuses fill values other than 0, so get_service_provision
  failed on the matrices of iduedu.od_matrix, whose fill value means unreachable. The stored entries
  are now read directly. uv.lock moves to pandas 3.1.2 and geopandas 1.2.1, so that CI tests what a
  new installation gets.

* ci: weekly tests with the newest dependencies

uv.lock hid that pandas 3.1 broke service provision of released versions. Every Monday the offline
  tests run for the last release from PyPI and for master with the newest dependencies; on 3.2.2
  this check fails on that bug.

* docs: verify the site in Google Search Console

* ci(release): build macOS wheels on Linux

Hosted macOS runners are often unavailable, and a job that no runner takes is cancelled after 15
  minutes: 3.2.0 and 3.2.2 were published only after a rerun. The crate has no C dependencies, so
  Zig links the abi3 wheels for both architectures on Linux without a macOS SDK.

* test: use the example graph when no OSM server answers

* ci: Intel Mac in pull requests, Apple Silicon in the weekly check

Hosted Apple Silicon machines are often unavailable and held up pull requests; an Intel one is found
  at once. The weekly check runs the released arm64 wheel, which is built on Linux, on a real
  machine.


## v3.2.2 (2026-12-22)

### Performance Improvements

- **visibility**: Shared rays in the viewshed catchment; Cargo.lock synced on release
  ([#29](https://github.com/IDUclub/ObjectNat/pull/29),
  [`de43ffd`](https://github.com/IDUclub/ObjectNat/commit/de43ffda9044fd8b3bc66a5154425f8b8b445463))

* perf(visibility): cast shared rays once in the viewshed catchment

Observers that stand at the same point with the same eye height but different view distances (for
  example distance bands with their own weights) cast the same lines of sight. They are now tested
  together: one line per cell, counted for every observer whose view distance reaches the cell.

Six distance bands over central Saratov (42 thousand eyes) run 2.2-2.7 times faster. Counts are
  identical, sums of weights differ by rounding only (3e-14); observers without repeats take the
  same time as before.

* test(visibility): shared eyes with different view distances count like single observers

count_grid on repeated eyes in any order, equal radii, discs past the grid edge, a disc smaller than
  a cell and an eye whose small disc misses the grid is compared with per-observer visible_cells.

* fix(release): keep rust/Cargo.lock at the released version

semantic-release bumped rust/Cargo.toml but not Cargo.lock, so every local build rewrote the lock.
  The build command now runs cargo update --workspace (only the crate itself, locked dependencies
  stay) and the lock is a release asset. Cargo.lock is synced to 3.2.1 here.

* test: rebuild log sinks after capfd closes its stream

The IduEdu logging test left the loguru sinks on the capfd stream, which is closed after the test,
  so later warnings printed 'Logging error ... I/O operation on closed file'. A fixture requested
  before capfd now restores the level after capfd is torn down.


## v3.2.1 (2026-12-18)

### Bug Fixes

- Require IduEdu 3.6.2, keep its log messages in its own sink, skip retested CI on master
  ([#28](https://github.com/IDUclub/ObjectNat/pull/28),
  [`8eeb284`](https://github.com/IDUclub/ObjectNat/commit/8eeb284afc36f171d62b7807913ecb21064b38e1))

* ci: skip tests on master that the pull request already ran on the same files

A squash merge of a pull request that was up to date with master puts on master the tree its last
  pull-request run tested. A new first job, Tested in a pull request, finds the merged pull request
  through the GitHub API, takes the conclusion of the last quality run on its head and compares the
  head tree with the master tree. When the run passed and the trees match, lint, the Rust job and
  the offline test matrix are skipped. The coverage job still runs: it keeps the coverage baseline
  and badge and renders the test images for the assets branch. Skipped jobs leave the workflow
  successful, so Release starts as before. Any other push (master moved on before the merge, a push
  without a pull request) runs everything.

* fix: require IduEdu 3.6.2 and keep its log messages in its own sink

IduEdu 3.6.1 applies the cutoff of a time window to the combined cost for stat="mean" and
  percentiles, so "mean" is no longer stricter than the 85th percentile; docs, the profile
  docstring, the timetable notebook (re-run) and the RU catalogues say so. 3.6.2 stops
  generate_timetable from warning per route.

config.change_logger_lvl now filters iduedu records out of the ObjectNat sink and gives IduEdu its
  own sink back through iduedu.config.configure_logging, so IduEdu messages keep IduEdu's level and
  are printed once.


## v3.2.0 (2026-12-09)

### Features

- **accessibility**: Timetable routing on IduEdu 3.6 graphs
  ([#27](https://github.com/IDUclub/ObjectNat/pull/27),
  [`63b824a`](https://github.com/IDUclub/ObjectNat/commit/63b824a0fb1741325b210f7ce03d2ebff22a96ed))

ObjectNat now requires IduEdu 3.6, whose graphs can carry a timetable (GTFS or
  iduedu.generate_timetable).

- get_[stepped_]graph_isochrones take departure_time, stat, max_transfers and min_transfer_min;
  get_[stepped_]graph_coverage take the same with arrival_time. Without them the results are
  unchanged. - get_isochrone_profile: isochrones of the same origins for a series of departure
  times, each summarised over a window, with their area. - get_cumulative_opportunities: number (or
  weighted sum) of opportunities within reach of every object, the cost to the nearest one, and an
  optional opening-hours filter. - Docs: new Timetables page and example notebook (reliable
  isochrones, daily profile, schools within reach, transfers, opening hours, transit noise by hour),
  README sections, Russian translations. - Tests: time helpers and opening hours offline; the
  timetable functions on a generated timetable of the test graph. The cached test graph is rebuilt
  when it predates IduEdu 3.6. - rust/Cargo.lock follows the crate version 3.1.0.


## v3.1.0 (2026-11-20)

### Bug Fixes

- **accessibility**: Residual-time speed from the reached walk edges
  ([`32ec51e`](https://github.com/IDUclub/ObjectNat/commit/32ec51e9d0e5cc58363e54a8fc0012e7ff497576))

For weight_type="time_min" isochrones and coverage zones turn the time left at a reached node into a
  buffer distance. The speed for that was the median length_meter / time_min over all edges of the
  graph, transit edges of an intermodal graph included. Rounded lengths and times, steps and transit
  speeds made that median move whenever edges were added or removed anywhere in the graph, so the
  same reached nodes and times gave slightly different polygons.

The speed is now the median over the geometry edges whose both ends were reached: walk edges on walk
  and intermodal graphs, all edges on other graphs. get_graph_isochrones takes it per origin, the
  stepped functions and the coverage zones from their combined search. Without such edges it falls
  back to all geometry edges, then to all edges. Parts of the graph the search does not reach no
  longer change the result. Polygons move by at most about 5e-5 of their area on the St Petersburg
  intermodal graph (83.3333 instead of 83.3368 m/min there). The method pages and their Russian
  translation describe the rule.

### Documentation

- **i18n**: Drop stale comment lines from the insolation catalogue
  ([`d2158fb`](https://github.com/IDUclub/ObjectNat/commit/d2158fb588018b2c7e25f423ea1c822a76aa3a60))

### Features

- **insolation**: Building details from OSM tags and trees in 2.5D insolation
  ([`88fe6df`](https://github.com/IDUclub/ObjectNat/commit/88fe6df0a36817a9c465f7a7d01eb389a6bfec0a))

- building_details=True reads Simple 3D Buildings tags: roof shapes (exact flat, skillion, gabled,
  hipped, pyramidal, cone; facets or fallbacks for the rest), building parts and raised volumes
  (min_height). The part of an outline its parts do not cover stays a flat volume with the outline
  height. - trees (points, rows, woods) shade ground and facades with Beer-Lambert crown
  attenuation, deciduous season. - Faster: Rust grid classifier for receivers and facade points,
  vectorized scene preparation, an exact reach clip of buildings that cannot shade the area,
  per-cell height pruning in the ray kernel. - Flat 2.5D results are unchanged (bit-identical to
  v3.0.1). - Example data buildings_osm3d.parquet rebuilt with building:part ways that GDAL exported
  as lines.

- **skeleton**: Get_straight_skeleton for centre lines and roof faces of polygons
  ([`9e630b5`](https://github.com/IDUclub/ObjectNat/commit/9e630b583761b98e127ff7dbe703365dbcb6c945))

get_straight_skeleton(gdf, output="arcs" | "faces") exposes the vendored straight skeleton for
  GeoDataFrames: - "arcs": one LineString per skeleton arc with dist_start / dist_end, the distance
  from the polygon boundary; include_bisectors=False keeps only the arcs between inner vertices, the
  centre lines of road, river or corridor polygons with half their width as the distance; - "faces":
  one Polygon per polygon edge with ring and edge numbers, covering the polygon exactly; roof_angle
  returns them in 3D as the slopes of a hipped roof.

Polygons and MultiPolygon parts run in parallel in the new Rust batch kernel rust/src/skeleton.rs,
  exposed as straight_skeletons; polygons without a skeleton (crossing edges, zero-area rings, holes
  outside) are skipped with one warning counting them by reason. Results keep the source index and
  come back in the input CRS; a geographic CRS is projected to its UTM zone, so distances are in
  metres. On the 6652 example buildings the faces of all footprints take 0.17 s and cover them
  exactly. New docs page methods/skeleton with a figure, Russian translation, README entries.

### Refactoring

- **insolation**: Repository style for building details and trees
  ([`c0d634a`](https://github.com/IDUclub/ObjectNat/commit/c0d634a156f7aab1b72d631f9ded7c50e15ad135))

- Module-level logger in _trees.py and _building_details.py, as in the other modules. - Rust unit
  tests of roofs.rs, grid.rs and the tree kernels inline in their modules instead of separate
  *_tests.rs files included with #[path]. - tests/test_points_speed.py and tests/test_scene_speed.py
  renamed to test_insolation_points.py and test_insolation_scene.py: they compare the fast paths
  with reference results, they do not measure speed. - AGENTS.md lists the new modules; README and
  README_RU mention building details and trees. - rust/Cargo.lock carries the crate version 3.0.2.

- **rust**: Vendor the straight skeleton of geo-straight-skeleton 0.1.1
  ([`c16832f`](https://github.com/IDUclub/ObjectNat/commit/c16832f49a6859c5e290f4422157486c578f4102))

Hipped roofs used the crate geo-straight-skeleton 0.1.1, a young package with few users. Its code
  (about 2400 lines, no runtime dependencies) now lives in rust/src/straight_skeleton/ with its MIT
  licence and a header naming the source; only module paths changed and the optional geo-types
  integration was left out. The external dependency is gone from Cargo.toml and Cargo.lock.


## v3.0.2 (2026-11-19)

### Performance Improvements

- **accessibility**: Isochrones and coverage zones several times faster
  ([#25](https://github.com/IDUclub/ObjectNat/pull/25),
  [`0692002`](https://github.com/IDUclub/ObjectNat/commit/069200209ec900fa159edafb97b67b1d68847b4c))

Isochrones and coverage zones several times faster, with the same results. Routing in IduEdu takes
  under 0.1 s on a ready graph; almost all the time went into GEOS unions of node buffers, road
  buffers and Voronoi cells.

Changes: - New private module `objectnat/methods/accessibility/_geometry.py`: - point buffers that
  lie inside a bigger neighbour's polygon are dropped before the union (new Rust kernel
  `keep_point_buffers`, `rust/src/buffers.rs`); - buffers are unioned per spatial tile in one thread
  pool for all origins, and the tiles are merged by a parallel tree reduction (`max_workers` bounds
  the pool); - `"ways"` clips the road tiles by the radius area and keeps the components that hold a
  reachable node, holes filled; - Voronoi cells come from one ordered diagram (no point-in-cell
  join) and are dissolved by a parallel coverage union, with an area check and a plain union as
  fallback. - `uv.lock` moves to IduEdu 3.3.2; `rust/Cargo.lock` carries the crate version 3.0.1;
  AGENTS.md lists the new modules. - Public signatures and docstrings are unchanged.

Benchmark: St Petersburg intermodal graph (IduEdu 3.3.2, 560k nodes), 3 origins, step 5 min, all
  geometry types of `get_graph_isochrones`, `get_stepped_graph_isochrones`, `get_graph_coverage`,
  `get_stepped_graph_coverage`. Seconds before → after:

| Case | 15 min | 30 min | 60 min | |---|---:|---:|---:| | isochrones radius | 0.78 → 0.56 | 3.40 →
  1.24 | 20.9 → 6.4 | | isochrones ways | 2.39 → 1.27 | 23.1 → 4.8 | 215 → 29.6 | | isochrones
  separate | 1.37 → 0.60 | 8.19 → 1.32 | 48.1 → 6.5 | | stepped isochrones None / radius | 1.02 /
  1.64 → 0.43 / 0.67 | 4.28 / 8.59 → 1.17 / 1.73 | 17.9 / 42.8 → 4.4 / 6.3 | | stepped isochrones
  ways / separate | 4.13 / 1.05 → 1.09 / 0.38 | 33.3 / 4.95 → 4.51 / 1.29 | 222 / 22.2 → 20.2 / 6.2
  | | coverage None / radius / ways | 1.04 / 1.62 / 4.20 → 0.46 / 0.71 / 1.08 | 4.83 / 9.35 / 36.4 →
  1.44 / 1.75 / 4.69 | 19.8 / 43.0 / 214 → 5.7 / 6.2 / 20.0 | | stepped coverage None / radius /
  ways / separate | 1.03 / 1.66 / 4.23 / 1.09 → 0.44 / 0.65 / 1.09 / 0.39 | 4.56 / 10.1 / 37.1 /
  5.63 → 1.22 / 1.81 / 4.77 / 1.41 | 18.2 / 43.2 / 215 / 22.5 → 4.4 / 6.4 / 20.9 / 6.5 |

In all 42 cases the rows, indexes, CRS and `dist` values are equal and the symmetric difference is
  at most 2.1e-11 of the area.

Checked locally: black, isort, pylint 10/10, cargo fmt and clippy, 29 Rust tests, the full pytest
  suite including network tests (154 passed) on IduEdu 3.3.2 from PyPI.


## v3.0.1 (2026-11-17)

### Bug Fixes

- Support IduEdu 3.x ([#24](https://github.com/IDUclub/ObjectNat/pull/24),
  [`68e87c3`](https://github.com/IDUclub/ObjectNat/commit/68e87c31bba86c8b7c940b9d415dccb7d5ca00e5))

ObjectNat 3.0.0 pins `iduedu<3.0.0`, so it cannot be installed next to IduEdu 3.

- The bound is now `iduedu>=2.4.2,<4.0.0`; the lock moves to IduEdu 3.1.1. The routing functions
  ObjectNat calls (`multi_source_dijkstra`, `multi_source_dijkstra_nearest_source`,
  `single_source_dijkstra`, `dijkstra_parallel`) and
  `iduedu.graph.graph_inputs.resolve_graph_nodes_input` keep their signatures in IduEdu 3, so no
  code changes are needed. - IduEdu 3 reads `.osm.pbf` files with its own Rust reader, so the
  `osmium` test dependency is dropped. - README, README_RU, the installation section and the
  "Upgrading to 3.0" page say that IduEdu 3.x is supported and that only 2.x needs the `pbf` extra
  for cutting Geofabrik extracts; the Russian catalogues are updated.

Checked locally on IduEdu 3.1.1: the full test suite including the network tests (154 passed),
  pylint 10/10, black and isort clean, both docs builds without warnings, `docs/i18n.py check`
  clean.


## v3.0.0 (2026-11-06)

### Features

- Objectnat 3.0 — Rust engine, 2.5D and grid methods, deprecated parameters removed
  ([#23](https://github.com/IDUclub/ObjectNat/pull/23),
  [`63f3a53`](https://github.com/IDUclub/ObjectNat/commit/63f3a53332494b86359268795f32185cb7622e3e))

ObjectNat 3.0: the computationally intensive parts run in a compiled Rust engine, which also powers
  the new 2.5D and grid methods. The parameters of the former Python implementations are removed.
  See the new docs page "Upgrading to 3.0" (docs/upgrading.rst).

Changes on top of 2.2.0: - get_visibility no longer has method, resolution or parallel. -
  calculate_simplified_noise_frame no longer has visibility_parallel. - New "Upgrading to 3.0" page
  in English and Russian. - The installation notes ask for IduEdu 2.4.2.

BREAKING CHANGE: get_visibility no longer accepts method, resolution or parallel, and
  calculate_simplified_noise_frame no longer accepts visibility_parallel; radius isochrones and
  coverage follow the network by default (off_network_distance=150); building from source requires
  Rust.

### Breaking Changes

- Get_visibility no longer accepts method, resolution or parallel, and
  calculate_simplified_noise_frame no longer accepts visibility_parallel; radius isochrones and
  coverage follow the network by default (off_network_distance=150); building from source requires
  Rust.


## v2.2.0 (2026-11-06)

### Features

- Objectnat 2.2 — insolation, 2.5D viewsheds, isovists, noise grid and rasters on a Rust core
  ([#22](https://github.com/IDUclub/ObjectNat/pull/22),
  [`290c240`](https://github.com/IDUclub/ObjectNat/commit/290c240638a7a439fae9ad6ec331013d4490f5eb))

ObjectNat 2.2: new 2.5D and grid methods on a Rust core, plus faster existing methods.

## New

- **Insolation**: `get_insolation`, the direct sun hours on the ground among buildings and terrain,
  for single days or periods. `get_facade_insolation` gives the same per floor on facades. - **2.5D
  visibility**: `get_viewshed` and `get_viewshed_catchment`, lines of sight over building heights
  and terrain, including a raised target point (`target_height`). - **Isovists**: isovist metrics in
  `get_visibility`, plus `get_isovist_grid` and `get_visibility_catchment` with exact visibility in
  Rust. `method="simple"` is now a deprecated alias. - **Noise**: `simulate_noise_grid`, a
  receiver-grid model in Rust. It handles point, line and polygon sources, first-order reflections
  and diffraction around one or two building corners. - **Provision**: the allocation runs in Rust
  and accepts sparse OD matrices. - **Accessibility**: - Radius isochrones and coverage follow the
  network (`off_network_distance`). - Per-origin isochrones are faster. - **Rasters**: `Raster` and
  `rasterize` turn grid results into matplotlib maps, GeoTIFF files and folium web maps on a grey
  base map.

## Fixes

- Noise and visibility no longer mutate their inputs, and their method validation is fixed. -
  Reflection simulation is now deterministic. - The first stepped band keeps the sources and their
  surroundings.

## Build and docs

- maturin build with the abi3 extension `objectnat._rust`. The release builds wheels for Linux,
  macOS and Windows. - IduEdu >= 2.4.2. The examples use `iduedu.use_pbf`. - Docs and examples are
  rewritten, with a full Russian translation (`docs/locale/ru`).


## v2.1.0 (2026-09-30)

### Bug Fixes

- **noise**: Replace multiprocessing queue for macOS
  ([#19](https://github.com/IDUclub/ObjectNat/pull/19),
  [`b403d01`](https://github.com/IDUclub/ObjectNat/commit/b403d01c52307c272800dad61857d65936e55400))

### Features

- Support Python 3.13 and 3.14
  ([`32689b3`](https://github.com/IDUclub/ObjectNat/commit/32689b3c796d3e68b42a997d5cf4d743acc61dad))

- expand the supported Python range to 3.11-3.14

- update the IduEdu compatibility constraint

- preserve compatibility with the Google Colab runtime

- add Python-specific dependency floors where required

- add Linux, Windows, and macOS compatibility CI jobs

- update installation documentation


## v2.0.1 (2026-09-16)

### Bug Fixes

- **accessibility**: Build isochrone and coverage geometry from pedestrian nodes only
  ([#18](https://github.com/IDUclub/ObjectNat/pull/18),
  [`0460e92`](https://github.com/IDUclub/ObjectNat/commit/0460e92ead41b6fac2812b9238b0bde55485c870))

- on walk and intermodal graphs, draw Voronoi cells and buffers around the end nodes of walk edges;
  transit route nodes carry the search but their distance includes the boarding wait

- collapse nodes that share a location onto the smallest distance, so route nodes on one stop no
  longer put the same cell into several bands or several coverage zones

- add regression tests for stepped isochrones and coverage zones, and refresh the isochrone and
  coverage notebooks

### Continuous Integration

- Replace Codecov with coverage comments, point links to IDUclub and refresh examples for IduEdu 2.1
  ([`71fb89d`](https://github.com/IDUclub/ObjectNat/commit/71fb89d105e0e9b4e83d83acb85adb1458c99ee9))

- replace Codecov with python-coverage-comment-action and publish test images from a separate job

- let Docs run manually and build only with the docs dependency group

- keep the changelog editable, rewrite the 2.0.0 entry and bump CITATION.cff with each release

- point repository, wiki and asset links to IDUclub and add a citing section

- lock iduedu 2.1.0 and recompute the OD matrix and the isochrone, coverage and provision notebooks
  with it


## v2.0.0 (2026-07-10)

ObjectNat 2.0.0 moves every graph-based method from NetworkX to the IduEdu 2.0 `UrbanGraph` model, returns service provision as a structured `ProvisionResult`, and rebuilds packaging, CI and releases around uv and python-semantic-release. It is a breaking release; see **Upgrading from 1.x** below and the [migration guide](https://iduclub.github.io/ObjectNat/migration_1_to_2.html).

### Highlights

- **Graphs from IduEdu.** Isochrones and coverage run directly on `iduedu.UrbanGraph` and its Numba Dijkstra kernels; ObjectNat no longer builds or converts NetworkX graphs.
- **Structured provision results.** `get_service_provision` returns a `ProvisionResult` with a sparse building-service flow matrix and helpers that attach metrics to buildings, services and links.
- **Noise through vegetation.** Layered tree attenuation and robust shadow sectors in `simulate_noise`.
- **Leaner dependencies.** NetworkX and scikit-learn are no longer required.

### Upgrading from 1.x

- Graph-based methods take an `iduedu.UrbanGraph` as the first positional argument instead of a `networkx.Graph`; all other arguments are keyword-only.
- Renamed functions: `get_accessibility_isochrones` -> `get_graph_isochrones`, `get_accessibility_isochrone_stepped` -> `get_stepped_graph_isochrones`.
- Renamed arguments: `nx_graph` -> `urban_graph`, `points`/`point` -> `gdf_origins`, `gdf_to` -> `gdf_destinations`, `weight_value` -> `weight_value_cutoff`, `isochrone_type`/`step_type` -> `geometry_type`.
- Isochrones return one `GeoDataFrame` instead of the `(isochrones, pt_stops, pt_routes)` tuple.
- `get_service_provision` returns a `ProvisionResult` instead of a tuple of GeoDataFrames; build the tables with `get_provision_buildings`, `get_provision_services` and `get_provision_links`. `recalculate_links` accepts and returns a `ProvisionResult`.
- Removed: `gdf_to_graph`, `graph_to_gdf`, `get_clusters_polygon` (point clustering) and the `math_utils` module.
- Requires Python 3.11-3.12, `iduedu>=2.0.0`, `pandas>=3.0` and `numpy>=2.4`.

### Features

#### Accessibility on UrbanGraph

- New `objectnat.methods.accessibility` package with `get_graph_isochrones`, `get_stepped_graph_isochrones`, `get_graph_coverage`, `get_stepped_graph_coverage` and the graph-free `get_radius_coverage`.
- Origins and destinations are GeoDataFrames, matched to their nearest graph nodes or read from a `graph_node_id` column, or plain node ids.
- Isochrones for several origins run in one parallel Numba call (`max_workers`); coverage runs a reversed multi-source search from the destinations.
- `geometry_type="ways"` builds geometry from pedestrian (`type == "walk"`) edges only on walk and intermodal graphs, so transit legs no longer stretch the shape.

#### Service provision

- `ProvisionResult` holds `flow` (a sparse building-service matrix), `demand_rows`, `capacity_rows`, the aligned `distance_matrix` and the `threshold`.
- `get_provision_buildings`, `get_provision_services` and `get_provision_links` turn a result into GeoDataFrames for mapping or export.
- `seed` makes the demand allocation reproducible.

#### Noise

- `simulate_noise` attenuates noise through vegetation layer by layer and uses signed-angle shadow sectors.
- `source_position_buffer_r` handles sources located inside buildings or trees.
- `get_air_resist_ratio` is exported from `objectnat.methods.noise`.

### Project

- Flat package layout (`objectnat/`, `tests/`) built with uv and hatchling; the version lives in `objectnat/_version.py`.
- Releases are automated with python-semantic-release from Conventional Commits.
- CI is split into Tests and Coverage (lint, Python 3.11 and 3.12), Release and Docs workflows; rendered test images still publish to the `assets` branch.
- Added `AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.editorconfig` and `.gitattributes`; the documentation, migration guide and example notebooks are updated for 2.0.


## v1.4.1 (2025-11-27)

### Bug Fixes

- **get_visibility**: Added filter on obstacles geometry
  ([`3e671ab`](https://github.com/IDUclub/ObjectNat/commit/3e671abbda4f342774eb3ecd61d1d573a3ed775d))


## v1.4.0 (2025-11-26)

### Bug Fixes

- **0.5.1**: Pt data getter updated according to IduEdu 0.5.0
  ([`e451dde`](https://github.com/IDUclub/ObjectNat/commit/e451dde16f3950a374a445b7021979dae549ee2e))

- **coverage_zone**: Wrong filter
  ([`2066343`](https://github.com/IDUclub/ObjectNat/commit/20663438c7954676678c45c3c9f9f47726d508df))

- **invalid crs**: Reproject data to same crs
  ([`1f063b7`](https://github.com/IDUclub/ObjectNat/commit/1f063b7c0756ce8d06cd1effdfc81669ae9f32c3))

- **simplified_noise_frame**: - when no obstacles, point was providing to visibility not as gdf in
  utm crs, but expected in 4326
  ([`cd239cf`](https://github.com/IDUclub/ObjectNat/commit/cd239cfae77572349667c598c8ec7c6df7169d75))

### Chores

- _version.py changed
  ([`b9caa14`](https://github.com/IDUclub/ObjectNat/commit/b9caa1499b2d0c305fa2623305a0f71d3ac6dffe))

- Changed test images naming + added refs to new branch
  ([`93289e3`](https://github.com/IDUclub/ObjectNat/commit/93289e36e16b8bce5c4f58081cd25debfab48e2a))

- Readme_ru.md update
  ([`34b72ff`](https://github.com/IDUclub/ObjectNat/commit/34b72ffa06d9fcc9feef6f8e984f8d4787277ffe))

### Code Style

- Fix wrong code source in make and linted
  ([`541b8a3`](https://github.com/IDUclub/ObjectNat/commit/541b8a3f17939e86bd55784ec87fa8474a755a15))

### Continuous Integration

- Added file removing before commiting new in assets
  ([`a41cd04`](https://github.com/IDUclub/ObjectNat/commit/a41cd0476b85ce39314b1e270fd838a2ad1059d5))

- Added git removing
  ([`f9d3517`](https://github.com/IDUclub/ObjectNat/commit/f9d351782ddab31a0dfdff29aa36b97e786990cb))

- Added permission to write
  ([`9057f79`](https://github.com/IDUclub/ObjectNat/commit/9057f79bffee0b8901b5b75ba56db47b9edbb6ca))

- Assets orphan automation
  ([`23e3cc3`](https://github.com/IDUclub/ObjectNat/commit/23e3cc30ebd12e11c26888792d5456999c3462a9))

- Changed workflow activation branch
  ([`5790e0b`](https://github.com/IDUclub/ObjectNat/commit/5790e0bbdc379d28299f84313e492657abba7dce))

- Removed pyarrow install step
  ([`d551d82`](https://github.com/IDUclub/ObjectNat/commit/d551d82edd40b99e75188794166f487957a4c912))

- **deploy-docs**: - added new step for docs deployment
  ([`4fbc058`](https://github.com/IDUclub/ObjectNat/commit/4fbc05826e8915e145f44c5e472f9f376fbbf83f))

- **jobs united in one**: No more venv rebuilding
  ([`8f2132f`](https://github.com/IDUclub/ObjectNat/commit/8f2132f6648fcbdbf578297eba628dfa53527d0c))

### Documentation

- Readme links changed to iduclub by default
  ([`b834317`](https://github.com/IDUclub/ObjectNat/commit/b83431726a4f728389413e32c78d4031d99b68ca))

- Wrong ref to badges
  ([`5e6e601`](https://github.com/IDUclub/ObjectNat/commit/5e6e601502a6f3cfd525bf76c518f220e9d896e2))

- **init**: - refactored all docstrings to Google style
  ([`3896e61`](https://github.com/IDUclub/ObjectNat/commit/3896e612accb1050dd1525b884d902313f46f2b9))

- **readme**: Fixed links to docs
  ([`1e3930a`](https://github.com/IDUclub/ObjectNat/commit/1e3930a8bb7362d272cb21855d88b0db66410b13))

### Features

- **1.1.0**: - added pre commits
  ([`9252e1b`](https://github.com/IDUclub/ObjectNat/commit/9252e1b1c50a2ef0db4b82415cf6f82981759371))

- **coverage_zone**: - new metric instead old
  ([`1626820`](https://github.com/IDUclub/ObjectNat/commit/16268205a1e3ae573ae3a5b73e5c28bcaa727f88))

- **coverage_zone**: Added exception catches
  ([`3d8afba`](https://github.com/IDUclub/ObjectNat/commit/3d8afba9896a69b9a5223c1b969cd5871864df8a))

- **dev**: Stepped coverage zones
  ([`d584c65`](https://github.com/IDUclub/ObjectNat/commit/d584c65ddf841dab4a259a584eeb94f367ea5804))

- **gdf2graph+noise_frame**: - added efficient gdf2graph method for future work
  ([`1f22973`](https://github.com/IDUclub/ObjectNat/commit/1f22973558e17d013b60614f850a830ffc4dc6fd))

- **noise simulation**: - added ability to simulate with trees (only on 1st iter)
  ([`b5d0936`](https://github.com/IDUclub/ObjectNat/commit/b5d093688de23f667700e7f093b83f60fed2bce2))

- **noise simulation**: - added noise reduce from trees
  ([`366ceb3`](https://github.com/IDUclub/ObjectNat/commit/366ceb3a629d037f68aa45195e5295531810a024))

- **noise simulation**: - Reflections are done
  ([`1014649`](https://github.com/IDUclub/ObjectNat/commit/101464957836e53abf6f5cbbee5eba4105089fb4))

- **Noise simulation + lint + new example data**: - implemented parallel noise_sim.py
  ([`19ebddb`](https://github.com/IDUclub/ObjectNat/commit/19ebddb8325e69a4ec016a048efbdcc6683f0b55))

- **visibility_analysis**: - bugfix
  ([`9b808bb`](https://github.com/IDUclub/ObjectNat/commit/9b808bb9097dfbad74ff0123e513aff490b8234e))

- **visibility_analysis**: - fixed when point_from is on building wall
  ([`2d5fc70`](https://github.com/IDUclub/ObjectNat/commit/2d5fc70043bf22ad06f589cf369dce74f5ce9d72))

- **visibility_analysis**: - new geom utils
  ([`75e34c5`](https://github.com/IDUclub/ObjectNat/commit/75e34c5ed1c78c3f5432261cdf416c5cc7da4e75))

- **visibility_analysis**: - performance increasement
  ([`fb25e3f`](https://github.com/IDUclub/ObjectNat/commit/fb25e3f1aa4882f5a0ee6482556466be08369592))

### Refactoring

- **noise frame and etc**: - much increased the noise_frame performance
  ([`403d8de`](https://github.com/IDUclub/ObjectNat/commit/403d8de3b11c34a57fef3c8474394f50ed1ecf66))

- **visibility**: - merged two dif funcs in one with param `method`
  ([`2afd2fe`](https://github.com/IDUclub/ObjectNat/commit/2afd2fedb675022266d18694a9b50484ee0e63d9))

- **visibility**: Work in progress
  ([`0008e78`](https://github.com/IDUclub/ObjectNat/commit/0008e78f57796ca357caab9fb59aa5463f11f214))

### Testing

- Bug fixes and new tests
  ([`21d61a3`](https://github.com/IDUclub/ObjectNat/commit/21d61a30fb64d5cb9cebc81bc0bde0601d403638))
