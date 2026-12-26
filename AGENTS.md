# AGENTS.md

Guidance for any coding agent (Claude Code, Cursor, Copilot, Codex, Aider, Windsurf, etc.) working in this
repository. All commands below are plain shell/CLI and assume no specific agent or IDE.

## graphify (recommended for exploring this codebase)

[graphify](https://github.com/Graphify-Labs/graphify) turns this repository into a navigable knowledge graph
(god nodes, community structure, cross-file relationships) and is the recommended way to answer questions about
the codebase — prefer it over blind grep/file-walking.

The graph is **not committed** (`graphify-out/` is git-ignored); each contributor generates it locally.

Activate it:

```bash
pip install graphifyy          # or: uv tool install graphifyy
graphify .                     # build the graph into graphify-out/ (AST is free; docs use an LLM)
```

If your runtime exposes a `/graphify` command or a graphify skill, use that instead of the raw CLI.

Rules (once `graphify-out/graph.json` exists):

- For codebase questions, run `graphify query "<question>"`. Use `graphify path "<A>" "<B>"` for relationships and
  `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than
  `GRAPH_REPORT.md` or raw grep output.
- If `graphify-out/wiki/index.md` exists, use it for broad navigation instead of raw source browsing.
- Read `graphify-out/GRAPH_REPORT.md` only for broad architecture review, or when query/path/explain do not surface
  enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

# Project guide

## Project Overview

**ObjectNat** is an open-source library for object-level geospatial analysis on city networks: accessibility
isochrones, coverage zones, service provision, visibility analysis, and noise simulation.

Graphs come from **[IduEdu](https://github.com/IDUclub/IduEdu)** (`UrbanGraph`); ObjectNat consumes them and never
builds networks itself. Python 3.11–3.14. Package manager: **uv** (lockfile: `uv.lock`, committed). Build
backend: maturin (Python package + Rust extension `objectnat._rust` from `rust/`).

## Commands

```bash
# Install all dependency groups
uv sync --all-groups            # or: make install-dev

# Run the test suite (first run downloads OSM data: Overpass, Geofabrik as fallback)
uv run pytest                   # or: make test

# Run all tests that do not need the network
uv run pytest -q -m "not network"

# Run a single test file / a single test by name
uv run pytest tests/test_coverage_zones.py -v
uv run pytest tests/test_isochrones.py -k "radius" -v

# Coverage
uv run pytest --cov=objectnat --cov-report=term-missing   # or: make coverage

# Format / lint
uv run isort objectnat tests    # or: make format
uv run black objectnat tests
uv run pylint objectnat         # or: make lint

# Build docs (English, then Russian into html/ru)    # or: make docs
uv run sphinx-build -b html docs docs/_build/html
uv run sphinx-build -b html -D language=ru -d docs/_build/doctrees-ru docs docs/_build/html/ru

# Russian translation of the docs: add new/changed text to the catalogues, then check nothing is untranslated
uv run python docs/i18n.py update                   # or: make docs-i18n
uv run python docs/i18n.py check                    # or: make docs-i18n-check (CI fails on untranslated text)

# Rust extension (built automatically by `uv sync`; needs a Rust toolchain): checks and unit tests
(cd rust && cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release)

```

## Architecture

### Central input: IduEdu `UrbanGraph`

Every graph-based method takes an `iduedu.UrbanGraph` (not NetworkX). It stores the network as two GeoDataFrames —
`nodes_gdf` (point geometries, unique index = node id) and `edges_gdf` (columns `u`, `v`, `geometry`,
`length_meter`, `time_min`) — and exposes Numba-accelerated Dijkstra (`multi_source_dijkstra`,
`single_source_dijkstra`, `dijkstra_parallel` with `output="distances"`, `multi_source_dijkstra_nearest_source`).
ObjectNat calls these directly; it does not reimplement routing. Default weight: `time_min`; alternative: `length_meter`.

### Module layout

```
objectnat/
  __init__.py        — re-exports the public surface (config, _api.*, __version__)
  _api.py            — single import hub; all public symbols come from here
  _config.py         — global config (logger level, tqdm toggle)
  _version.py        — VERSION for objectnat.__version__ (semantic-release bumps it)
  methods/
    accessibility/   — isochrones + coverage on UrbanGraph
      isochrones.py  — get_graph_isochrones, get_stepped_graph_isochrones
      coverage.py    — get_graph_coverage, get_stepped_graph_coverage
      needs.py       — get_everyday_needs (nearest place of every category, 15-minute city)
      surface.py     — get_isochrone_raster, get_coverage_raster: cost of every cell without bands, streets pinned
      radius.py      — get_radius_coverage (graph-free: points + radius + Voronoi)
      _utils.py      — shared geometry builders (Voronoi cells, radius/ways/separate/stepped)
      _geometry.py   — fast GEOS unions behind them: buffers pruned by containment (Rust), unions per spatial
                       tile in one thread pool with a parallel tree merge, Voronoi cells dissolved by coverage union
    provision/       — get_service_provision, recalculate_links, clip_provision, ProvisionResult
                       (provision_calculating.py + provision_result.py + exceptions; _matrix.py reads
                       dense or pandas-sparse OD matrices without densifying them)
    noise/           — simulate_noise_grid (Rust receiver grid, heights and terrain), get_road_noise (levels of
                       streets by OSM class), noise_reduce helpers
    insolation/      — get_insolation (sun hours on a ground grid), get_facade_insolation (per floor on facades),
                       get_facade_daylight (sky component and the wall opposite, daylight.py);
                       building details, trees and terrain; NOAA sun position for single days or periods
      _points.py     — native point-in-polygon filters with GEOS fallback for uncertain results
      _trees.py      — expands OSM tree features and prepares crowns with seasonal light attenuation
    ecology/         — get_ecological_network (green cores, corridors and their breaks; region, city, district),
                       get_environment_field, get_housing_environment, get_problem_areas
      scales.py      — NetworkScale: sizes of the three levels
      network.py     — land cover masks, resistance, assembly of the network
      _elements.py, _axes.py, _routes.py, _grid.py — cores and nodes, axes along water, corridors, raster helpers
      environment.py — greenery in view against noise in 5 km tiles, homes and problem areas
    water/           — get_water_network (river discharge and hydraulics), simulate_spill (rivers and open water)
      network.py     — WaterNetwork from mapped waterways, polygons, runoff and optional gauges
      spill.py       — SpillResult and OpenWaterSpill: concentrations, arrival times, snapshots and mass balance
    air/             — get_road_emissions (traffic to exhaust), simulate_air_pollution (mean concentration on a grid)
      pollution.py   — AirPollution, sources on two grids, extra concentration in streets between buildings
      _weather.py, _dispersion.py, _chemistry.py — hourly turbulence, mean plume by direction and distance, NO2
    visibility/      — get_visibility (exact visibility polygons, isovist metrics), get_isovist_grid
                       (isovist metrics on a grid), get_viewshed / get_viewshed_catchment (2.5D: lines of sight
                       over building heights and terrain), visibility catchment
    utils/
      inputs.py      — read_layer, read_area: checks of all input tables; legacy_arguments: old argument names with a warning
      buildings.py   — get_building_heights and the one rule for heights and storeys
      trees.py       — TreeSettings: sizes and light of trees without tags
      geom_utils.py  — geometry helpers shared across methods
      examples.py    — load_example: example data of the docs, downloaded once and checked by SHA-256
      scene.py       — 2.5D scene for insolation and viewsheds: building heights, terrain, local CRS
      skeleton.py    — get_straight_skeleton: centre lines (arcs with distances) and roof faces of polygons
      _building_details.py — OSM building parts, roof and height tags turned into volumes for the roof mesher
      raster.py      — Raster (values, transform, crs) and rasterize: grid points of insolation, noise, catchment
                       and isovist grids to rasters (matplotlib, GeoTIFF, folium); grid methods record their grid
                       in attrs; noise takes output="zones" | "receivers" | "both"
      vectorize.py   — isolines, value bands, class polygons and Horn slope and aspect
rust/                — Rust crate compiled by maturin into the extension `objectnat._rust` (PyO3, abi3)
  src/visibility.rs  — exact batch visibility polygons (grid index, critical directions, rayon)
  src/provision.rs   — gravity-probabilistic provision allocation on sparse OD entries (rayon)
  src/insolation.rs  — 2.5D scene (walls with roof heights + terrain grid): sunlight rays, lines of sight (rayon)
  src/roofs.rs       — builds piecewise-planar roof meshes, using a straight skeleton for hipped roofs
  src/straight_skeleton/ — vendored straight skeleton (MIT)
  src/skeleton.rs    — straight skeletons of many polygons in parallel, flattened for numpy (rayon)
  src/grid.rs        — classifies points against polygons and flags uncertain results for GEOS
  src/contours.rs    — marching squares and triangles, with contour and ring tracing (rayon)
  src/raster.rs      — distance masks and straight paths with a price of turns for the ecological network
  src/field.rs       — travel cost off the streets (fast marching), around buildings, for accessibility rasters
  src/viewshed.rs    — footprint rasterization, per-observer visible cells and catchment counts (rayon)
  src/noise.rs       — receiver-grid noise: direct paths and diffraction around one or two building corners
                       (Maekawa / ISO 9613-2), energy sum (rayon)
  src/echoes.rs      — reflections for noise.rs: chains of up to `reflections` walls near the source or the receiver
  src/water.rs       — river width measurements, open-water currents and conservative spill transport
  src/air.rs         — vertical spread of plumes, kernels around a source, buildings along streets
  src/buffers.rs     — point buffers that lie inside a bigger neighbour's polygon (k-d tree), dropped before unions
  src/lib.rs         — Python bindings (`visibility_polygons`, `provision_allocate`, `noise_grid_energy`)
```

### Rust extension

ObjectNat is built with maturin (`pyproject.toml` → `[tool.maturin]`): the Python package plus one compiled
module, `objectnat._rust`, from `rust/`. Python code converts GeoPandas/shapely data to numpy arrays and
calls it (see `objectnat/methods/visibility/_native.py`); the public API stays in Python and does not change.
There is no pure-Python fallback, so any machine building from source needs Rust. Versions in `pyproject.toml`, `rust/Cargo.toml`,
`objectnat/_version.py` and `CITATION.cff` are bumped together by semantic-release.

### QGIS plugin

`qgis_plugin/objectnat_qgis/` (GPL-2.0-or-later, not part of the PyPI package) shows ObjectNat in the Processing toolbox.
It runs `worker.py` in a separate process with its own packages, because QGIS ships older numpy, scipy and geopandas; see
`qgis_plugin/README.md`. A change of a public function used in `worker.py` needs a change there (`tests/test_qgis_plugin.py`).
`.github/workflows/qgis-plugin.yml` sends the version of `metadata.txt` to plugins.qgis.org after a release.

### Public accessibility API (all keyword-only after the graph)

- `get_graph_isochrones(urban_graph, *, weight_value_cutoff, origins=..., geometry_type="radius"|"ways"|"separate", ...)`
- `get_stepped_graph_isochrones(urban_graph, *, geometry_type="voronoi"|"radius"|"ways"|"separate", step=..., ...)`
- `get_graph_coverage(urban_graph, *, destinations=..., geometry_type="voronoi"|"radius"|"ways", ...)`
- `get_stepped_graph_coverage(urban_graph, *, geometry_type="voronoi"|"radius"|"ways"|"separate", step=..., ...)`
- `get_isochrone_raster(urban_graph, *, origins=..., buildings=..., barriers=..., cell_size=5, ...)` -> `Raster`
- `get_coverage_raster(urban_graph, *, destinations=..., ...)` -> `CoverageRaster(cost, zone)`

Coverage runs the search **reversed** (from destinations); isochrones run **outward** from origins. On
intermodal/walk graphs only pedestrian (`type == "walk"`) edges shape `geometry_type="ways"`, and only their end
nodes shape any geometry (`select_geometry_nodes` in `_utils.py`): transit route nodes carry the search but their
distance includes the boarding wait, and several of them can share one stop location.

### Inputs of public functions

The same thing has the same name everywhere: `territory` (where to calculate), `mask` (cuts the result), `cell_size`,
`observers`, `sources`, `origins`, `destinations`, `buildings`; no `gdf` in names. Read tables with `read_layer` and areas
with `read_area`, heights with `building_heights` (`height`, else `building:levels`, else `default_height`), terrain with
`terrain_context` or `read_terrain`. Data problems go to `config.logger.warning`, not to `warnings`. A renamed argument of a
released function stays accepted through `@legacy_arguments` until the next major version and gets a row in
`docs/upgrading.rst`. Tables come back in the CRS of the main input, rasters in the local metric CRS.

### Coding conventions

- Line length: 120 characters (black + pylint).
- Imports sorted with isort (multi-line style 3, trailing comma); `isort` skips `__init__.py`.
- All public API must be reachable via `from objectnat import ...` through `_api.py`.
- Graph methods accept `iduedu.UrbanGraph`; do not add NetworkX-based graph handling to method code.

### Tests

`tests/` (flat, not a package). `conftest.py` builds a session-scoped intermodal `UrbanGraph` for OSM relation
1114252 via Overpass, falling back to the Geofabrik extract (`iduedu.use_pbf`, cut file cached in
`tests/test_cache/geofabrik/`) when Overpass does not answer, then to the graph of the example data, and caches the graph
as `tests/test_cache/*.urbangraph`.
Matplotlib runs on the `Agg` backend
(set in conftest). Example data (buildings, services, graph etc.) lives under `docs/methods/examples/examples_data/`;
`load_example` reads it there in a checkout. A changed or new file needs its SHA-256 in `examples.py`. Notebooks load data
only with `load_example`, so that they also run in Google Colab.

`.github/workflows/newest-dependencies.yml` runs the offline tests every Sunday with the newest dependencies: for the last
release from PyPI and for master. A failure of the release means that new users have a broken version: fix it on master
and move `uv.lock` to the versions that broke it.

### Documentation in two languages

English is the source; Russian lives in gettext catalogues `docs/locale/ru/LC_MESSAGES/<page>.po` (pages, notebook
markdown and the docstrings autodoc shows). `docs/conf.py` sets `locale_dirs`, one catalogue per page and the
language switch (`docs/_ext/navigation.py`: the Russian site is the `ru/` subdirectory of the English one).
**Whenever English text changes — a page, a notebook text cell, a public docstring — run `docs/i18n.py update`,
translate every empty or `#, fuzzy` entry (keep markup, roles, literals and links; decimal commas in Russian prose)
and finish with `docs/i18n.py check`.** Containers of nested lists (`Text:  - a - b`) stay identical to the
English; the update step keeps them so. `README_RU.rst` mirrors `README.rst`.

### Theme and main page

The site uses the Shibuya theme. `docs/_ext/navigation.py` makes the header menu from the toctrees of `docs/index.rst`
(a caption becomes a drop-down list), so a new page only needs a toctree entry. The main page is plain reStructuredText
laid out by `docs/_static/home.css`; `docs/home_maps.py` draws its maps in `docs/home/` from the example data: run it
again when a method on the main page changes its result. Installation and the table of all functions are in
`docs/start.rst`. Russian labels of the theme itself are in `docs/locale/ru/LC_MESSAGES/sphinx.po`.

### Search engines and AI assistants

`docs/_ext/discover.py` (local Sphinx extension) writes page descriptions, Open Graph tags, `sitemap.xml`, `llms.txt`,
`llms-full.txt` and redirects from removed pages. Every `.rst` page starts with `.. meta::` (`:title:` as people search
for the task, `:description:` up to 300 characters). A new public function needs a row in `docs/llms.md` (the build
warns about missing and unknown names); a renamed or removed one needs a row in `docs/renamed.rst`, and a removed page
an entry in `REDIRECTS`.

### Releases

The version lives in `pyproject.toml`, `rust/Cargo.toml`, `objectnat/_version.py` and `CITATION.cff`;
python-semantic-release bumps all four (and refreshes `uv.lock` and `rust/Cargo.lock`) on push to `master` from
Conventional Commits, then the release workflow builds the sdist and abi3 wheels for Linux/macOS/Windows and publishes
them — see CONTRIBUTING.md. Never bump the version or tag by hand.
