"""ObjectNat outside of QGIS: its own package folder and its own process.

QGIS ships its versions of numpy, scipy and geopandas, and other plugins depend on them. ObjectNat needs newer ones,
so its packages go to a separate folder of the QGIS profile and are used only by a separate Python process.
"""

import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from qgis.core import QgsApplication, QgsProcessingException

from .i18n import tr

# worker.py uses the argument names of this major version of ObjectNat
MAJOR = 4
REQUIREMENTS = [f"objectnat>={MAJOR},<{MAJOR + 1}", "rasterio>=1.4,<2", "pyarrow>=18.1,<26"]
MIN_PYTHON = (3, 11)
WORKER = Path(__file__).with_name("worker.py")
# GDAL and PROJ settings of QGIS would lead the packages to data files of other versions
FOREIGN_VARIABLES = ("PYTHONPATH", "PROJ_LIB", "PROJ_DATA")


def home() -> Path:
    return Path(QgsApplication.qgisSettingsDirPath()) / "objectnat"


def packages() -> Path:
    return home() / f"packages-py{sys.version_info[0]}{sys.version_info[1]}"


def installed_version() -> str | None:
    for info in packages().glob("objectnat-*.dist-info"):
        return info.name.split("-")[1].removesuffix(".dist")
    return None


def problem() -> str:
    """Why the tools cannot run; empty when they can. Packages of an older plugin stay after its update."""
    version = installed_version()
    if version is None:
        return tr("Run the tool “Install or update ObjectNat” first.")
    if version.split(".")[0] != str(MAJOR):
        text = tr(
            "ObjectNat {} is installed, this plugin needs ObjectNat {}. Run the tool “Install or update ObjectNat”."
        )
        return text.format(version, MAJOR)
    return ""


def python() -> str:
    """The Python interpreter of QGIS; in the application itself ``sys.executable`` is QGIS."""
    version = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    folders = [Path(sys.exec_prefix), Path(sys.exec_prefix) / "bin", Path(sys.base_prefix) / "bin"]
    folders += [Path(QgsApplication.prefixPath()) / "bin", Path(sys.executable).parent]
    names = ["python.exe"] if os.name == "nt" else [version, "python3"]
    for folder in folders:
        for name in names:
            if (folder / name).is_file():
                return str(folder / name)
    found = shutil.which(version)
    if found is None:
        raise QgsProcessingException(tr("The Python interpreter of QGIS was not found."))
    return found


def variables() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in FOREIGN_VARIABLES and not k.startswith("GDAL_")}
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    return env


def run(command: list, env: dict, feedback, on_line) -> int:
    """Run a process, hand its output over line by line and stop it when the user cancels."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with subprocess.Popen(
        [str(part) for part in command],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        creationflags=flags,
    ) as process:
        lines = queue.Queue()

        def read():
            for line in process.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        while True:
            if feedback.isCanceled():
                process.kill()
                raise QgsProcessingException(tr("Cancelled."))
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                return process.wait()
            on_line(line)


def install(feedback) -> str:
    """Install or update the packages; the previous ones stay until the new ones are complete."""
    if sys.version_info[:2] < MIN_PYTHON:
        raise QgsProcessingException(
            tr("ObjectNat needs Python 3.11 or newer, this QGIS has {}.").format(sys.version.split()[0])
        )
    target, fresh, old = packages(), packages().with_suffix(".new"), packages().with_suffix(".old")
    for folder in (fresh, old):
        shutil.rmtree(folder, ignore_errors=True)
    fresh.mkdir(parents=True)
    command = [python(), "-m", "pip", "install", "--target", fresh, "--only-binary", ":all:"]
    command += ["--no-warn-conflicts", "--disable-pip-version-check", "--progress-bar", "off", *REQUIREMENTS]
    if run(command, variables(), feedback, feedback.pushInfo) != 0:
        shutil.rmtree(fresh, ignore_errors=True)
        raise QgsProcessingException(tr("The packages could not be installed, see the messages of pip above."))
    if target.exists():
        target.rename(old)
    fresh.rename(target)
    shutil.rmtree(old, ignore_errors=True)
    return installed_version()


def calculate(job: Path, feedback) -> None:
    """Run the worker with a job file; its lines ``PROGRESS n`` and ``ERROR text`` have a meaning."""
    if problem():
        raise QgsProcessingException(problem())
    errors = []

    def on_line(line):
        if line.startswith("PROGRESS "):
            feedback.setProgress(float(line.split()[1]))
        elif line.startswith("ERROR "):
            errors.append(line[6:])
        elif line:
            feedback.pushInfo(line)

    env = variables()
    env["PYTHONPATH"] = str(packages())
    env["OBJECTNAT_QGIS_DATA"] = str(home())  # networks and extracts
    if run([python(), WORKER, job], env, feedback, on_line) != 0:
        raise QgsProcessingException("\n".join(errors) or tr("The calculation failed, see the messages above."))
