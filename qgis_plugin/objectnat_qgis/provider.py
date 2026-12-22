"""The ObjectNat group of the Processing toolbox."""

from pathlib import Path

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithm import Tool
from .install import InstallTool
from .tools import TOOLS

ICON = str(Path(__file__).parent / "icon.svg")


class ObjectNatProvider(QgsProcessingProvider):
    def id(self):
        return "objectnat"

    def name(self):
        return "ObjectNat"

    def longName(self):
        return "ObjectNat: accessibility, provision, visibility, noise, sunlight"

    def icon(self):
        return QIcon(ICON)

    def svgIconPath(self):
        return ICON

    def loadAlgorithms(self):
        self.addAlgorithm(InstallTool())
        for spec in TOOLS:
            self.addAlgorithm(Tool(spec))
