"""Build the archive of the QGIS plugin: ``python qgis_plugin/package.py`` writes ``dist/objectnat_qgis-<version>.zip``.

QGIS installs it from *Plugins - Manage and Install Plugins - Install from ZIP*; the same file goes to
https://plugins.qgis.org.
"""

import configparser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT / "objectnat_qgis"


def main() -> Path:
    metadata = configparser.ConfigParser()
    metadata.read(PLUGIN / "metadata.txt", encoding="utf-8")
    target = ROOT.parent / "dist" / f"objectnat_qgis-{metadata['general']['version']}.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(PLUGIN.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                archive.write(file, file.relative_to(ROOT).as_posix())
    return target


if __name__ == "__main__":
    print(main())
