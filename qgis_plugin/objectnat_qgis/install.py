"""The tool that installs ObjectNat: nothing is downloaded until the user runs it."""

from qgis.core import QgsProcessingAlgorithm, QgsProcessingOutputString

from . import environment
from .i18n import tr


class InstallTool(QgsProcessingAlgorithm):
    def createInstance(self):
        return InstallTool()

    def name(self):
        return "install"

    def displayName(self):
        return tr("Install or update ObjectNat")

    def group(self):
        return tr("Setup")

    def groupId(self):
        return "setup"

    def shortHelpString(self):
        version = environment.installed_version()
        state = tr("Installed version: {}.").format(version) if version else tr("ObjectNat is not installed yet.")
        text = tr(
            "Downloads ObjectNat and the packages it needs from PyPI (about 150 MB, 600 MB on disk) into a separate "
            "folder of the QGIS profile. Packages of QGIS and of other plugins are not changed. Run it once before the other tools "
            "and again to update."
        )
        return f"{text}\n\n{state}\n\n{environment.home()}"

    def helpUrl(self):
        return "https://iduclub.github.io/ObjectNat/"

    def initAlgorithm(self, configuration=None):
        self.addOutput(QgsProcessingOutputString("VERSION", tr("Installed version")))

    def processAlgorithm(self, parameters, context, feedback):
        version = environment.install(feedback)
        feedback.pushInfo(tr("Installed version: {}.").format(version))
        return {"VERSION": version}
