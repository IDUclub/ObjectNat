"""Registers the Processing provider; the plugin has no windows of its own."""

from qgis.core import QgsApplication

from .provider import ObjectNatProvider


class ObjectNatPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None

    def initProcessing(self):  # also called by qgis_process, without the interface
        self.provider = ObjectNatProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):
        self.initProcessing()

    def unload(self):
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
