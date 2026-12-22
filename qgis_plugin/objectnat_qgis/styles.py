"""Colours of loaded results: one hue from light to dark, blue for good or neutral values, orange for noise."""

from dataclasses import dataclass

from qgis.core import (
    QgsClassificationEqualInterval,
    QgsColorRampShader,
    QgsGradientColorRamp,
    QgsGradientStop,
    QgsGraduatedSymbolRenderer,
    QgsProcessingLayerPostProcessorInterface,
    QgsRasterBandStats,
    QgsRasterLayer,
    QgsRasterShader,
    QgsSingleBandPseudoColorRenderer,
    QgsSymbol,
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor

RAMPS = {
    "blue": ("#d5e6fb", "#5b9bea", "#0b3d85"),
    "orange": ("#fde3cf", "#ee8f45", "#8a3a05"),
    "sun": ("#3b3f6b", "#e58a4b", "#fff2b0"),
}
CLASSES = 6


def ramp(name: str) -> QgsGradientColorRamp:
    low, middle, high = (QColor(color) for color in RAMPS[name])
    result = QgsGradientColorRamp(low, high)
    result.setStops([QgsGradientStop(0.5, middle)])
    return result


@dataclass
class Style:
    """Colour ramp of a raster, or of a vector layer by ``column``."""

    ramp: str = "blue"
    column: str | None = None
    opacity: float = 0.85

    def processor(self):
        return _Processor(self)

    def raster(self, layer):
        stats = layer.dataProvider().bandStatistics(1, QgsRasterBandStats.Min | QgsRasterBandStats.Max)
        low, high = stats.minimumValue, stats.maximumValue
        if not low < high:
            return
        function = QgsColorRampShader(low, high, ramp(self.ramp), QgsColorRampShader.Interpolated)
        function.classifyColorRamp(CLASSES)
        shader = QgsRasterShader()
        shader.setRasterShaderFunction(function)
        layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))

    def vector(self, layer):
        if self.column is None or layer.fields().indexOf(self.column) < 0 or not layer.featureCount():
            return
        renderer = QgsGraduatedSymbolRenderer(self.column)
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        if symbol.symbolLayer(0).layerType() in ("SimpleFill", "SimpleMarker"):
            symbol.symbolLayer(0).setStrokeStyle(Qt.PenStyle.NoPen)
        if symbol.symbolLayer(0).layerType() == "SimpleMarker":
            symbol.setSize(1.2)
        renderer.setSourceSymbol(symbol)
        renderer.setClassificationMethod(QgsClassificationEqualInterval())
        renderer.updateClasses(layer, CLASSES)
        renderer.updateColorRamp(ramp(self.ramp))
        layer.setRenderer(renderer)


class _Processor(QgsProcessingLayerPostProcessorInterface):
    def __init__(self, style: Style):
        super().__init__()
        self.style = style

    def postProcessLayer(self, layer, context, feedback):
        if isinstance(layer, QgsRasterLayer):
            self.style.raster(layer)
        else:
            self.style.vector(layer)
        layer.setOpacity(self.style.opacity)
        layer.triggerRepaint()
