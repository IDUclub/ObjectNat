"""One Processing algorithm for every tool of ``tools.py``: collects parameters, runs the worker, loads results."""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from qgis.core import (
    QgsCoordinateTransformContext,
    QgsFeatureRequest,
    QgsFeatureSink,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDateTime,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsVectorFileWriter,
    QgsVectorLayer,
)

from . import environment
from .i18n import tr


@dataclass
class Spec:
    """A tool: ``name`` is also the function of the worker, ``parameters`` builds the parameter definitions."""

    name: str
    title: str
    group: str
    help: str
    page: str
    parameters: object
    choices: dict = field(default_factory=dict)  # enum parameter -> values passed to the worker
    styles: dict = field(default_factory=dict)  # output -> styles.Style


class Tool(QgsProcessingAlgorithm):
    def __init__(self, spec: Spec):
        super().__init__()
        self.spec = spec
        self.styles = []  # QGIS does not keep a reference to post-processors

    def createInstance(self):
        return Tool(self.spec)

    def name(self):
        return self.spec.name

    def displayName(self):
        return tr(self.spec.title)

    def group(self):
        return tr(self.spec.group)

    def groupId(self):
        return self.spec.group.lower().replace(" ", "_")

    def shortHelpString(self):
        return tr(self.spec.help)

    def helpUrl(self):
        return f"https://iduclub.github.io/ObjectNat/{self.spec.page}"

    def initAlgorithm(self, configuration=None):
        for definition in self.spec.parameters():
            self.addParameter(definition)

    def canExecute(self):
        if environment.installed_version():
            return True, ""
        return False, tr("Run the tool “Install or update ObjectNat” of this group first.")

    def processAlgorithm(self, parameters, context, feedback):
        with tempfile.TemporaryDirectory(prefix="objectnat_", ignore_cleanup_errors=True) as folder:
            job, sinks = self.collect(parameters, context, Path(folder))
            path = Path(folder) / "job.json"
            path.write_text(json.dumps(job), encoding="utf-8")
            environment.calculate(path, feedback)
            results = {}
            for name, file in job["outputs"].items():
                results[name] = self.save(name, file, parameters, context) if name in sinks else file
                self.style(results[name], name, context)
            return results

    def collect(self, parameters, context, folder: Path):
        """Job of the worker: layers as GeoPackage files and plain values."""
        job = {"tool": self.spec.name, "layers": {}, "values": {}, "outputs": {}}
        sinks = set()
        for definition in self.parameterDefinitions():
            name = definition.name()
            args = (parameters, name, context)
            if isinstance(definition, QgsProcessingParameterFeatureSource):
                job["layers"][name] = self.export(definition, args, folder / f"{name}.gpkg")
            elif isinstance(definition, QgsProcessingParameterFeatureSink):
                if parameters.get(name) is not None:
                    job["outputs"][name] = str(folder / f"out_{name}.gpkg")
                    sinks.add(name)
            elif isinstance(definition, QgsProcessingParameterRasterDestination):
                job["outputs"][name] = self.parameterAsOutputLayer(*args)
            elif isinstance(definition, QgsProcessingParameterFileDestination):
                job["outputs"][name] = self.parameterAsFileOutput(*args)
            else:
                job["values"][name] = self.value(definition, args)
        return job, sinks

    def value(self, definition, args):
        parameters, name, _ = args
        if isinstance(definition, QgsProcessingParameterEnum):
            return self.spec.choices[name][self.parameterAsEnum(*args)]
        if isinstance(definition, QgsProcessingParameterBoolean):
            return self.parameterAsBool(*args)
        if parameters.get(name) in (None, "") and definition.defaultValue() is None:
            return None
        if isinstance(definition, QgsProcessingParameterNumber):
            return self.parameterAsDouble(*args)
        if isinstance(definition, QgsProcessingParameterField):
            return (self.parameterAsFields(*args) or [None])[0]
        if isinstance(definition, QgsProcessingParameterDateTime):
            return self.parameterAsDateTime(*args).date().toString("yyyy-MM-dd")
        if isinstance(definition, QgsProcessingParameterExtent):
            crs = self.parameterAsExtentCrs(*args)
            return {"wkt": self.parameterAsExtentGeometry(*args).asWkt(), "crs": crs.toWkt()}
        if isinstance(definition, QgsProcessingParameterFile):
            return self.parameterAsFile(*args)
        raise QgsProcessingException(f"Unsupported parameter {name}")

    def export(self, definition, args, path: Path):
        source = self.parameterAsSource(*args)
        if source is None:
            if definition.flags() & definition.FlagOptional:
                return None
            raise QgsProcessingException(self.invalidSourceError(args[0], args[1]))
        if not source.sourceCrs().isValid():
            raise QgsProcessingException(tr("The layer “{}” has no coordinate system.").format(source.sourceName()))
        layer = source.materialize(QgsFeatureRequest())
        options = QgsVectorFileWriter.SaveVectorOptions()
        options.driverName = "GPKG"
        # the column of row numbers of the file; a field of the layer with this name may have repeated values
        options.attributes = [i for i, f in enumerate(layer.fields()) if f.name().lower() != "fid"]
        options.skipAttributeCreation = not options.attributes
        error = QgsVectorFileWriter.writeAsVectorFormatV3(layer, str(path), QgsCoordinateTransformContext(), options)
        if error[0] != QgsVectorFileWriter.NoError:
            raise QgsProcessingException(error[1])
        return str(path)

    def save(self, name, file, parameters, context):
        """Copy a result of the worker to the output chosen by the user."""
        layer = QgsVectorLayer(file, name, "ogr")
        if not layer.isValid():
            raise QgsProcessingException(tr("The result cannot be read: {}").format(file))
        fields = layer.fields()
        if fields.indexOf("fid") == 0:
            fields.remove(0)
        sink, destination = self.parameterAsSink(parameters, name, context, fields, layer.wkbType(), layer.crs())
        if sink is None:
            raise QgsProcessingException(self.invalidSinkError(parameters, name))
        skip = len(layer.fields()) - len(fields)
        for feature in layer.getFeatures():
            attributes = feature.attributes()[skip:]
            feature.setFields(fields, True)
            feature.setAttributes(attributes)
            sink.addFeature(feature, QgsFeatureSink.FastInsert)
        del sink
        return destination

    def style(self, destination, name, context):
        style = self.spec.styles.get(name)
        if style is not None and context.willLoadLayerOnCompletion(destination):
            processor = style.processor()
            self.styles.append(processor)
            context.layerToLoadOnCompletionDetails(destination).setPostProcessor(processor)
