# ObjectNat for QGIS

Tools of ObjectNat in the Processing toolbox of QGIS, without writing code. The interface is in English and Russian.

![Isochrones of schools in QGIS](https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/qgis_isochrones.png)

| Group | Tools |
|---|---|
| Accessibility | isochrones, service coverage zones, service provision, a network saved for a larger area |
| Sunlight | sunlight hours on the ground and on facades |
| Noise | noise map around roads, points and areas |
| Visibility | isovists, viewsheds over building heights, how many observers see each place, openness of space |
| Geometry | centre lines of polygons |

Every tool is a usual Processing dialog with a description, so it also works in batch mode, in models and from Python.

![Dialog of the tool Isochrones](https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/qgis_isochrones_dialog.png)

To try the tools, take the [example data](https://github.com/IDUclub/ObjectNat/tree/master/docs/methods/examples/examples_data)
of ObjectNat: buildings with storeys, schools with capacity and trees of one district (GeoParquet files, QGIS opens them by
drag and drop).

## Installation

1. In QGIS 3.34 or newer, QGIS 4 included, open *Plugins → Manage and Install Plugins* and install
   [ObjectNat](https://plugins.qgis.org/plugins/objectnat_qgis/). Versions before 0.3.1 are marked as experimental: to see
   them, turn on *Show also experimental plugins* in the settings. The Python of QGIS must be 3.11 or newer; the Windows
   installers have 3.12. To install from source, build the archive with
   `python qgis_plugin/package.py` and choose *Install from ZIP*.
2. Open *Processing → Toolbox → ObjectNat* and run *Install or update ObjectNat* once. It downloads about 150 MB
   from PyPI.

## Streets and public transport

The accessibility tools build the network around the layer from OpenStreetMap data. Choose where the data comes from:

| Source | When |
|---|---|
| Overpass server (default) | small areas; the public servers are overloaded at times |
| Geofabrik extract | the smallest extract that covers the area is downloaded once (up to hundreds of megabytes, an interrupted download is continued) and works offline afterwards |
| Own `.osm.pbf` file | you already have an extract; a whole region works too, a 660 MB file takes about half a minute |
| Saved network | a `.urbangraph` file from the tool *Save a network* or from IduEdu |

A network once built is kept in the QGIS profile and reused for the same area.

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

## Publishing

Raise `version` in `metadata.txt` and add a line to `changelog`. After the next release of the library the workflow
`.github/workflows/qgis-plugin.yml` builds the plugin from the release tag, once PyPI has that release, and sends it to
the QGIS catalogue, where it waits for approval. A run by hand on `master` does the same for the newest release. A change
of the plugin alone needs no release: run the workflow by hand with `from_master`, if the plugin works with the ObjectNat
already on PyPI. It needs the repository secret `QGIS_PLUGIN_TOKEN`, a token from
the [page of the plugin](https://plugins.qgis.org/plugins/objectnat_qgis/tokens/).

## License

The plugin uses the QGIS API and is distributed under the GNU GPL, version 2 or later (`objectnat_qgis/LICENSE`). The
ObjectNat library, which it runs as a separate program, stays under BSD-3-Clause.
