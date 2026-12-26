"""Checks of the tables that users pass in, the same for every method, and arguments of ObjectNat 3."""

import functools
import inspect
import warnings

import geopandas as gpd
import numpy as np
import shapely

from objectnat import config

logger = config.logger

KINDS = ("Point", "LineString", "Polygon")
REMOVED_IN = "5.0"


def is_metric(crs) -> bool:
    """Whether the coordinates are true metres: Web Mercator's are not away from the equator."""
    return crs.is_projected and crs.axis_info[0].unit_conversion_factor == 1 and crs.to_epsg() != 3857


def _geometry_column(data: gpd.GeoDataFrame, name: str) -> str:
    if data.active_geometry_name is None:
        raise ValueError(f"{name} has no geometry column")
    if data.crs is None:
        raise ValueError(f"{name} must have a CRS")
    return data.active_geometry_name


def read_layer(data, name: str, *, crs=None, kinds: tuple[str, ...] = KINDS) -> gpd.GeoDataFrame:
    """
    A copy of an input layer in ``crs`` with its index, valid geometries of the wanted ``kinds`` and the geometry
    column called ``geometry``. Rows without a usable geometry are left out with a warning.
    """
    if isinstance(data, gpd.GeoSeries):
        data = data.to_frame("geometry")
    if not isinstance(data, gpd.GeoDataFrame):
        raise TypeError(f"{name} must be a GeoDataFrame, not {type(data).__name__}")
    active = _geometry_column(data, name)
    if active != "geometry":
        data = data.drop(columns="geometry", errors="ignore").rename_geometry("geometry")
    present = ~(data.geometry.isna() | data.geometry.is_empty)
    wanted = present & data.geom_type.str.removeprefix("Multi").str.replace("LinearRing", "LineString").isin(kinds)
    if not present.all():
        logger.warning(f"{name}: {int((~present).sum())} rows without a geometry are left out")
    if not wanted[present].all():
        logger.warning(f"{name}: {int((present & ~wanted).sum())} rows are left out, not {' or '.join(kinds)}")
    data = data[wanted].copy()
    if "Polygon" in kinds:
        broken = ~data.geometry.is_valid & (shapely.get_dimensions(data.geometry.array) == 2)
        if broken.any():
            logger.warning(f"{name}: {int(broken.sum())} invalid polygons are repaired")
            shapes = data.geometry.to_numpy().copy()
            shapes[broken] = shapely.make_valid(shapes[broken], method="structure", keep_collapsed=False)
            data = data.set_geometry(gpd.GeoSeries(shapes, index=data.index, crs=data.crs))
            data = data[~data.geometry.is_empty]
    return data if crs is None else data.to_crs(crs)


def read_area(area, name: str, *, shapely_crs=None, crs=None):
    """
    One valid geometry in ``crs`` from a GeoDataFrame, a GeoSeries or a shapely geometry in ``shapely_crs``, the CRS of
    the main table of the method.
    """
    if isinstance(area, shapely.Geometry):
        if shapely_crs is None:
            raise ValueError(f"{name} is a shapely geometry of unknown CRS: pass a GeoDataFrame or a GeoSeries")
        area = gpd.GeoSeries([area], crs=shapely_crs)
    elif isinstance(area, gpd.GeoDataFrame):
        area = area[_geometry_column(area, name)]
    elif not isinstance(area, gpd.GeoSeries):
        raise TypeError(f"{name} must be a GeoDataFrame, a GeoSeries or a shapely geometry, not {type(area).__name__}")
    if area.crs is None:
        raise ValueError(f"{name} must have a CRS")
    area = area[~(area.isna() | area.is_empty)]
    if area.empty:
        raise ValueError(f"{name} is empty")
    if crs is not None:
        area = area.to_crs(crs)
    return shapely.union_all(shapely.make_valid(area.array, method="structure", keep_collapsed=False))


def check_positive(**values) -> None:
    """Raise ``ValueError`` for the first of the named numbers that is not positive and finite."""
    for name, value in values.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number; got {value!r}")


def _deprecated(function: str, text: str, level: int = 4) -> None:
    warnings.warn(
        f"{function}: {text}. The old form stops working in ObjectNat {REMOVED_IN}.", FutureWarning, stacklevel=level
    )


def legacy_arguments(
    *, renamed=None, removed=(), voronoi=False, buildings: str | None = None, terrain=False, trees=False
):
    """
    Accept keyword arguments of ObjectNat 3 with a ``FutureWarning``.

    Args:
        renamed: Old name to new name.
        removed: Names that have no effect any more.
        voronoi: Turn ``geometry_type=None`` into ``"voronoi"``.
        buildings: Parameter with the buildings: ``height_column``, ``storeys_column`` and ``storey_height`` are turned
            into a call of :func:`get_building_heights`.
        terrain: Turn ``terrain_height_column`` and ``terrain_cell`` into a :class:`Raster`.
        trees: Turn ``tree_height``, ``leaf_on`` and the other tree arguments into :class:`TreeSettings`.
    """
    renamed = renamed or {}

    def decorate(function):
        signature = inspect.signature(function)
        known, title = signature.parameters, function.__name__

        def convert(args, kwargs):
            old = {name: kwargs.pop(name) for name in list(kwargs) if name not in known}
            for name in [n for n in old if n in renamed]:
                if renamed[name] in kwargs:
                    raise TypeError(f"{title}() got both {name!r} and its new name {renamed[name]!r}")
                _deprecated(title, f"{name!r} is called {renamed[name]!r} now")
                kwargs[renamed[name]] = old.pop(name)
            for name in [n for n in old if n in removed]:
                _deprecated(title, f"{name!r} has no effect")
                old.pop(name)
            bound = signature.bind_partial(*args, **kwargs)
            if buildings:
                _legacy_heights(title, old, bound.arguments, buildings)
            if terrain:
                _legacy_terrain(title, old, bound.arguments)
            if trees:
                _legacy_trees(title, old, bound.arguments)
            if old:
                raise TypeError(f"{title}() got an unexpected keyword argument {next(iter(old))!r}")
            return bound.args, bound.kwargs

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if not kwargs.keys() <= known.keys():
                args, kwargs = convert(args, kwargs)
            if voronoi and kwargs.get("geometry_type", "") is None:
                _deprecated(title, "geometry_type=None is called 'voronoi' now", 3)
                kwargs["geometry_type"] = "voronoi"
            return function(*args, **kwargs)

        return wrapper

    return decorate


def _legacy_heights(title, old, arguments, name):
    from .buildings import get_building_heights  # pylint: disable=import-outside-toplevel

    options = {key: old.pop(key) for key in ("height_column", "storeys_column", "storey_height") if key in old}
    if not options:
        return
    _deprecated(title, f"pass {name}=get_building_heights({name}, ...) instead of {', '.join(options)}", 5)
    if arguments.get(name) is None or len(arguments[name]) == 0:
        return
    if "storey_height" in arguments:  # still an argument of the facades
        options["storey_height"] = arguments["storey_height"]
    options.setdefault("storeys_column", None)
    if options["storeys_column"] is None and options.get("height_column", "") is None:
        if arguments.get("default_height") is None:
            raise ValueError(f"{name} have no height: height_column and storeys_column are None")
    arguments[name] = get_building_heights(arguments[name], **options)


def _legacy_terrain(title, old, arguments):
    from .raster import Raster  # pylint: disable=import-outside-toplevel

    column, cell = old.pop("terrain_height_column", None), old.pop("terrain_cell", None)
    if column is None and cell is None:
        return
    _deprecated(title, "pass terrain=Raster.from_polygons(terrain, column, cell_size=...) for terrain polygons", 5)
    if isinstance(arguments.get("terrain"), gpd.GeoDataFrame):
        arguments["terrain"] = Raster.from_polygons(arguments["terrain"], column or "height", cell_size=cell or 5.0)


TREE_ARGUMENTS = {
    "tree_height": "height",
    "tree_crown_diameter": "crown_diameter",
    "tree_crown_base": "crown_base",
    "tree_transmittance": "transmittance",
    "tree_spacing": "spacing",
    "leaf_on": "leaf_on",
    "sunlit_threshold": "sunlit_threshold",
}


def _legacy_trees(title, old, arguments):
    from .trees import TreeSettings  # pylint: disable=import-outside-toplevel

    options = {new: old.pop(name) for name, new in TREE_ARGUMENTS.items() if name in old}
    if not options:
        return
    if "tree_settings" in arguments:
        raise TypeError(f"{title}() got both tree_settings and tree arguments of ObjectNat 3")
    _deprecated(title, "pass tree_settings=TreeSettings(" + ", ".join(f"{name}=..." for name in options) + ")", 5)
    arguments["tree_settings"] = TreeSettings(**options)
