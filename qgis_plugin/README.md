# ObjectNat for QGIS

Tools of ObjectNat in the Processing toolbox of QGIS, without writing code. The interface is in English and Russian.

| Group | Tools |
|---|---|
| Accessibility | isochrones, service coverage zones, service provision, download of a network from OpenStreetMap |
| Sunlight | sunlight hours on the ground and on facades |
| Noise | noise map around roads, points and areas |
| Visibility | isovists, viewsheds over building heights, how many observers see each place, openness of space |
| Geometry | centre lines of polygons |

## Installation

1. Build the archive with `python qgis_plugin/package.py` and choose *Plugins → Manage and Install Plugins → Install from
   ZIP* in QGIS 3.34 or newer (its Python must be 3.11 or newer; the Windows installers have 3.12).
2. Open *Processing → Toolbox → ObjectNat → Setup* and run *Install or update ObjectNat* once. It downloads about 150 MB
   from PyPI.

QGIS 4 (Qt 6) is not tested yet, so the plugin does not offer itself there.

## How it works

ObjectNat needs newer versions of numpy, scipy and geopandas than QGIS ships, and other plugins rely on the versions of
QGIS. So the packages go to the folder `objectnat` of the QGIS profile, and every tool runs `worker.py` in a separate
Python process that sees only them. Layers travel as GeoPackage files. To remove everything, delete that folder.

| File | Purpose |
|---|---|
| `tools.py` | parameters of the tools, one `Spec` each |
| `worker.py` | calculations, one function per tool; needs no QGIS and is tested by `tests/test_qgis_plugin.py` |
| `algorithm.py` | Processing algorithm of a `Spec`: collects parameters, runs the worker, loads the results |
| `environment.py` | package folder and separate process |
| `styles.py`, `i18n.py` | colours of the results, Russian texts |

A new tool is a `Spec` in `tools.py`, a function of the same name in `worker.py` and its texts in `i18n.py`.

Try a tool without the interface: `qgis_process run objectnat:insolation -- BUILDINGS=buildings.gpkg RASTER=sun.tif`.

## License

The plugin uses the QGIS API and is distributed under the GNU GPL, version 2 or later (`objectnat_qgis/LICENSE`). The
ObjectNat library, which it runs as a separate program, stays under BSD-3-Clause.
