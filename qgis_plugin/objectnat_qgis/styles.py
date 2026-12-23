"""Colours of loaded results: one hue from light to dark, blue for good or neutral values, orange for noise."""

from collections import deque
from dataclasses import dataclass

from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsClassificationEqualInterval,
    QgsColorRampShader,
    QgsGradientColorRamp,
    QgsGradientStop,
    QgsGraduatedSymbolRenderer,
    QgsProcessingLayerPostProcessorInterface,
    QgsRasterBandStats,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRendererCategory,
    QgsSingleBandPseudoColorRenderer,
    QgsSymbol,
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor

from .i18n import tr

RAMPS = {
    "blue": ("#d5e6fb", "#5b9bea", "#0b3d85"),
    "orange": ("#fde3cf", "#ee8f45", "#8a3a05"),
    "sun": ("#3b3f6b", "#e58a4b", "#fff2b0"),
}
CLASSES = 6
# QGIS deletes the tool right after the calculation, but colours the layers later: something has to keep the processors
ALIVE = deque(maxlen=100)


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
    bands: bool = False  # the column holds the upper limit of each band: one class per band

    def processor(self):
        processor = _Processor(self)
        ALIVE.append(processor)
        return processor

    def raster(self, layer):
        stats = layer.dataProvider().bandStatistics(1, QgsRasterBandStats.Stats.Min | QgsRasterBandStats.Stats.Max)
        low, high = stats.minimumValue, stats.maximumValue
        if not low < high:
            return
        function = QgsColorRampShader(low, high, ramp(self.ramp), QgsColorRampShader.Type.Interpolated)
        function.classifyColorRamp(CLASSES)
        shader = QgsRasterShader()
        shader.setRasterShaderFunction(function)
        layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))

    def vector(self, layer):
        if self.column is None or layer.fields().indexOf(self.column) < 0 or not layer.featureCount():
            return
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        if symbol.symbolLayer(0).layerType() in ("SimpleFill", "SimpleMarker"):
            symbol.symbolLayer(0).setStrokeStyle(Qt.PenStyle.NoPen)
        if symbol.symbolLayer(0).layerType() == "SimpleMarker":
            symbol.setSize(1.2)
        layer.setRenderer(self.categories(layer, symbol) if self.bands else self.classes(layer, symbol))

    def classes(self, layer, symbol):
        method = QgsClassificationEqualInterval()
        method.setLabelPrecision(2)
        renderer = QgsGraduatedSymbolRenderer(self.column)
        renderer.setSourceSymbol(symbol)
        renderer.setClassificationMethod(method)
        renderer.updateClasses(layer, CLASSES)
        renderer.updateColorRamp(ramp(self.ramp))
        return renderer

    def categories(self, layer, symbol):
        values = sorted(layer.uniqueValues(layer.fields().indexOf(self.column)))
        colors, renderer = ramp(self.ramp), QgsCategorizedSymbolRenderer(self.column)
        for number, value in enumerate(values):
            band = symbol.clone()
            band.setColor(colors.color(number / max(len(values) - 1, 1)))
            renderer.addCategory(QgsRendererCategory(value, band, tr("up to {}").format(f"{value:g}")))
        return renderer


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
