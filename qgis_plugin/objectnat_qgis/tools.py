"""Tools of the toolbox: parameters as the user sees them. The calculation is the worker function of the same name."""

from qgis.core import (
    QgsProcessing,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDateTime,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
)
from qgis.PyQt.QtCore import QDate, QDateTime, QTime

from .algorithm import Spec
from .i18n import tr
from .styles import Style

POINT, LINE, POLYGON = (
    QgsProcessing.SourceType.TypeVectorPoint,
    QgsProcessing.SourceType.TypeVectorLine,
    QgsProcessing.SourceType.TypeVectorPolygon,
)
ANY = QgsProcessing.SourceType.TypeVectorAnyGeometry
SOURCES = {
    "overpass": "Overpass server (small areas, no extra download)",
    "geofabrik": "Geofabrik extract (large download, then works offline)",
}
NETWORKS = {
    "walk": "Walking",
    "intermodal": "Walking and public transport",
    "drive": "Car",
}


def layer(name, title, *types, optional=False):
    return QgsProcessingParameterFeatureSource(name, tr(title), list(types), optional=optional)


def column(name, title, parent):
    kind = QgsProcessingParameterField.DataType.Numeric
    return QgsProcessingParameterField(name, tr(title), None, parent, kind, optional=True)


def number(name, title, default, low=0.0, high=None, integer=False):
    kind = QgsProcessingParameterNumber.Type.Integer if integer else QgsProcessingParameterNumber.Type.Double
    limits = {"minValue": low} if high is None else {"minValue": low, "maxValue": high}
    return QgsProcessingParameterNumber(name, tr(title), kind, default, **limits)


def choice(name, title, options, default=0):
    return QgsProcessingParameterEnum(name, tr(title), [tr(option) for option in options], defaultValue=default)


def area(title="Area (the whole layer if empty)"):
    return QgsProcessingParameterExtent("AREA", tr(title), optional=True)


def day(default):
    # noon, so that no time zone turns it into another day
    value = QDateTime(QDate.fromString(default, "yyyy-MM-dd"), QTime(12, 0))
    return QgsProcessingParameterDateTime("DATE", tr("Date"), QgsProcessingParameterDateTime.Type.Date, value)


def sink(name, title, kind=POLYGON, optional=False):
    return QgsProcessingParameterFeatureSink(name, tr(title), kind, optional=optional, createByDefault=not optional)


def raster(title):
    return QgsProcessingParameterRasterDestination("RASTER", tr(title))


def advanced(definition):
    definition.setFlags(definition.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
    return definition


def buildings():
    return [
        layer("BUILDINGS", "Buildings", POLYGON),
        column("HEIGHT", "Height, m", "BUILDINGS"),
        column("STOREYS", "Number of storeys (3 m each), where the height is unknown", "BUILDINGS"),
        number("DEFAULT_HEIGHT", "Height of the other buildings, m", 6),
    ]


def network():
    return [
        choice("NETWORK", "Network", NETWORKS.values()),
        *openstreetmap(),
        QgsProcessingParameterFile(
            "GRAPH", tr("Saved network (used instead of the above)"), extension="urbangraph", optional=True
        ),
    ]


def openstreetmap():
    """Where the streets come from."""
    return [
        choice("SOURCE", "Source of OpenStreetMap data", SOURCES.values()),
        QgsProcessingParameterFile(
            "PBF",
            tr("Own OpenStreetMap file, .osm.pbf (used instead of the source)"),
            optional=True,
            fileFilter="OpenStreetMap (*.osm.pbf *.pbf)",
        ),
    ]


NETWORK_NOTE = (
    "Streets and public transport come from OpenStreetMap: from an Overpass server, from a Geofabrik extract or from "
    "your own .osm.pbf file. The network around the layer is kept in the QGIS profile, so the next run is fast. "
    "“Save a network” builds one for a larger area."
)
HEIGHT_NOTE = "The height of a building is taken from the first field that has a value."

TOOLS = [
    Spec(
        "isochrones",
        "Isochrones",
        "Accessibility",
        "Areas reachable from every point within the given time or distance. With a step, the areas of all points "
        "are combined and split into bands.\n\n" + NETWORK_NOTE,
        "methods/isochrones.html",
        lambda: [
            layer("ORIGINS", "Points", POINT),
            *network(),
            choice("UNIT", "Units of the limit", ["Minutes", "Metres"]),
            number("CUTOFF", "Limit", 15, 0.1),
            number("STEP", "Step of the bands (0: one area per point)", 0),
            choice("SHAPE", "Shape", ["Buffers around reachable crossings", "Reachable streets"]),
            sink("OUTPUT", "Isochrones"),
        ],
        {
            "NETWORK": list(NETWORKS),
            "SOURCE": list(SOURCES),
            "UNIT": ["time_min", "length_meter"],
            "SHAPE": ["radius", "ways"],
        },
        {"OUTPUT": Style("blue", "dist", 0.6, bands=True)},
    ),
    Spec(
        "coverage",
        "Service coverage zones",
        "Accessibility",
        "Splits the area between services: every place belongs to the service it reaches fastest along the network. "
        "Zones do not overlap.\n\n" + NETWORK_NOTE,
        "methods/coverage.html",
        lambda: [
            layer("SERVICES", "Services", ANY),
            *network(),
            choice("UNIT", "Units of the limit", ["Minutes", "Metres"]),
            number("CUTOFF", "Limit", 15, 0.1),
            sink("OUTPUT", "Coverage zones"),
        ],
        {"NETWORK": list(NETWORKS), "SOURCE": list(SOURCES), "UNIT": ["time_min", "length_meter"]},
    ),
    Spec(
        "provision",
        "Service provision",
        "Accessibility",
        "Allocates the demand of buildings (for example, children of school age) to services with a limited capacity "
        "(school places). provision_value of a building is the share of its demand supplied within the limit.\n\n"
        + NETWORK_NOTE,
        "methods/provision.html",
        lambda: [
            layer("BUILDINGS", "Buildings", ANY),
            QgsProcessingParameterField(
                "DEMAND", tr("Demand"), None, "BUILDINGS", QgsProcessingParameterField.DataType.Numeric
            ),
            layer("SERVICES", "Services", ANY),
            QgsProcessingParameterField(
                "CAPACITY", tr("Capacity"), None, "SERVICES", QgsProcessingParameterField.DataType.Numeric
            ),
            *network(),
            number("CUTOFF", "Limit, minutes", 10, 0.1),
            sink("OUTPUT", "Provision of buildings"),
            sink("OUTPUT_SERVICES", "Load of services"),
            sink("OUTPUT_LINKS", "Links between buildings and services", LINE, optional=True),
        ],
        {"NETWORK": list(NETWORKS), "SOURCE": list(SOURCES)},
        {"OUTPUT": Style("blue", "provision_value", 1.0)},
    ),
    Spec(
        "network",
        "Save a network",
        "Accessibility",
        "Builds a network from OpenStreetMap for an area and saves it to a file that the accessibility tools can use "
        "without the internet.",
        "methods/isochrones.html",
        lambda: [
            QgsProcessingParameterExtent("AREA", tr("Area")),
            choice("NETWORK", "Network", NETWORKS.values(), 1),
            *openstreetmap(),
            QgsProcessingParameterFileDestination("GRAPH_FILE", tr("Network"), "UrbanGraph (*.urbangraph)"),
            sink("OUTPUT", "Edges of the network", LINE),
        ],
        {"NETWORK": list(NETWORKS), "SOURCE": list(SOURCES)},
    ),
    Spec(
        "insolation",
        "Sunlight hours on the ground",
        "Sunlight",
        "Hours of direct sun on a day for every cell of open ground, with shadows of buildings and, optionally, "
        "trees.\n\n" + HEIGHT_NOTE,
        "methods/insolation.html",
        lambda: [
            *buildings(),
            layer("TREES", "Trees or vegetation", ANY, optional=True),
            day("2026-06-21"),
            area(),
            number("CELL", "Cell size, m", 2, 0.25),
            raster("Sunlight hours"),
        ],
        styles={"RASTER": Style("sun")},
    ),
    Spec(
        "facades",
        "Sunlight hours on facades",
        "Sunlight",
        "Hours of direct sun on a day for points along the walls on every floor. meets_norm shows which points get "
        "the required hours of continuous sun.\n\n" + HEIGHT_NOTE,
        "methods/insolation.html",
        lambda: [
            *buildings(),
            day("2026-04-22"),
            area("Area: facades of the buildings in it (the whole layer if empty)"),
            number("SPACING", "Distance between the points, m", 3, 0.5),
            number("NORM", "Required hours of continuous sun", 2, 0),
            sink("OUTPUT", "Points on facades", POINT),
        ],
        styles={"OUTPUT": Style("sun", "sun_hours", 1.0)},
    ),
    Spec(
        "noise",
        "Noise map",
        "Noise",
        "Sound levels around roads, points and areas among buildings: direct sound, reflections and diffraction "
        "around corners. The level of a source is given at 1 m from it. Heights of buildings and ground effect are "
        "not used.",
        "methods/noise.html",
        lambda: [
            layer("SOURCES", "Sources of noise", ANY),
            column("LEVEL", "Sound level at 1 m, dB", "SOURCES"),
            number("DEFAULT_LEVEL", "Sound level of the other sources, dB", 75),
            layer("BUILDINGS", "Buildings", POLYGON),
            layer("TREES", "Trees or vegetation", POLYGON, optional=True),
            number("LOWEST", "Lowest level on the map, dB", 40),
            number("CELL", "Cell size, m", 3, 0.5),
            advanced(number("FREQUENCY", "Characteristic frequency, Hz", 1000, 63, 8000)),
            raster("Noise level"),
            sink("OUTPUT", "Noise zones, 5 dB each", optional=True),
        ],
        styles={"RASTER": Style("orange"), "OUTPUT": Style("orange", "noise_level", 0.6, bands=True)},
    ),
    Spec(
        "visibility",
        "Visibility polygons (isovists)",
        "Visibility",
        "Area visible from every point among buildings of any height, with the metrics of the isovist.",
        "methods/visibility.html",
        lambda: [
            layer("OBSERVERS", "Observers", POINT),
            layer("BUILDINGS", "Buildings", POLYGON),
            number("DISTANCE", "View distance, m", 300, 1),
            sink("OUTPUT", "Visible area"),
        ],
        styles={"OUTPUT": Style(opacity=0.5)},
    ),
    Spec(
        "viewshed",
        "Viewsheds over building heights",
        "Visibility",
        "Area visible from every point when low buildings do not hide what is behind them.\n\n" + HEIGHT_NOTE,
        "methods/visibility.html",
        lambda: [
            layer("OBSERVERS", "Observers", POINT),
            *buildings(),
            number("DISTANCE", "View distance, m", 500, 1),
            number("EYE", "Height of the eye above the ground, m", 1.6),
            number("TARGET", "Height of the target above the ground, m", 0),
            number("CELL", "Cell size, m", 2, 0.25),
            sink("OUTPUT", "Visible area"),
        ],
        styles={"OUTPUT": Style(opacity=0.5)},
    ),
    Spec(
        "exposure",
        "How many observers see each place",
        "Visibility",
        "Number of observers that see every cell, for example to find the most visible places or a hidden one.\n\n"
        + HEIGHT_NOTE,
        "methods/visibility.html",
        lambda: [
            layer("OBSERVERS", "Observers", POINT),
            *buildings(),
            number("DISTANCE", "View distance, m", 500, 1),
            number("TARGET", "Height of the target above the ground, m", 0),
            number("CELL", "Cell size, m", 5, 0.25),
            raster("Number of observers"),
        ],
        styles={"RASTER": Style("blue")},
    ),
    Spec(
        "openness",
        "Openness of space",
        "Visibility",
        "Share of the surroundings visible from every cell: high in squares, low in narrow yards.",
        "methods/visibility.html",
        lambda: [
            layer("BUILDINGS", "Buildings", POLYGON),
            area(),
            number("DISTANCE", "View distance, m", 150, 1),
            number("CELL", "Cell size, m", 5, 0.5),
            raster("Openness"),
        ],
        styles={"RASTER": Style("blue")},
    ),
    Spec(
        "centrelines",
        "Centre lines of polygons",
        "Geometry",
        "Centre lines of streets, rivers or corridors given as polygons, with the local width.",
        "methods/skeleton.html",
        lambda: [
            layer("POLYGONS", "Polygons", POLYGON),
            QgsProcessingParameterBoolean("BRANCHES", tr("Keep the branches that lead to corners"), False),
            sink("OUTPUT", "Centre lines", LINE),
        ],
    ),
]
