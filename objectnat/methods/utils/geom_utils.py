import geopandas as gpd
import numpy as np
import shapely
from shapely import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import polygonize

POLYGON_TYPE_ID = 3


def clip_polygons(geometries, mask) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorised ``GeoDataFrame.clip(mask, keep_geom_type=True).explode()`` for polygonal geometries.

    Returns the polygon parts of ``geometry ∩ mask`` (collections and multi-parts flattened, lines and
    points dropped) and, for each part, the position of the input geometry it comes from.
    """
    geometries = np.asarray(geometries, dtype=object)
    if geometries.size == 0 or mask is None or mask.is_empty:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
    clipped = shapely.intersection(geometries, mask)
    parts, owner = shapely.get_parts(clipped, return_index=True)
    # collections may hold multi-parts: flatten once more
    parts, inner = shapely.get_parts(parts, return_index=True)
    owner = np.asarray(owner, dtype=np.int64)[inner]
    keep = (shapely.get_type_id(parts) == POLYGON_TYPE_ID) & ~shapely.is_empty(parts)
    return parts[keep], owner[keep]


def polygons_to_multilinestring(geom: Polygon | MultiPolygon) -> MultiLineString:

    def polygon_to_lines(polygon: Polygon) -> list[LineString]:
        return [LineString(polygon.exterior), *(LineString(interior) for interior in polygon.interiors)]

    if geom.geom_type == "Polygon":
        return MultiLineString(polygon_to_lines(geom))
    if geom.geom_type == "MultiPolygon":
        return MultiLineString([line for polygon in geom.geoms for line in polygon_to_lines(polygon)])
    raise TypeError(f"Expected Polygon or MultiPolygon, got {geom.geom_type}")


def overlay_by_value(gdf: gpd.GeoDataFrame, column: str, how: str = "max") -> gpd.GeoDataFrame:
    """
    Split overlapping polygons into faces, give each face the ``how`` ("max" or "min") of ``column`` over the
    polygons covering it, and dissolve faces of equal value.
    """
    faces = gpd.GeoDataFrame(
        geometry=list(polygonize(gdf.geometry.apply(polygons_to_multilinestring).union_all())), crs=gdf.crs
    )
    points = faces.copy()
    points.geometry = faces.representative_point()
    joined = points.sjoin(gdf[[column, "geometry"]], predicate="within")
    if joined.empty:
        return gpd.GeoDataFrame({column: []}, geometry=[], crs=gdf.crs)
    value = joined.groupby(level=0)[column].agg(how)
    result = gpd.GeoDataFrame({column: value.to_numpy()}, geometry=faces.geometry.loc[value.index].values, crs=gdf.crs)
    return result.dissolve(by=column, as_index=False)
