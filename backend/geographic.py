"""
geographic.py - Geographic data model, GIS operations and the geographic modification engine.

Responsibilities
----------------
* Unified Geographic Data Model (one GeoDataFrame shared by every other module).
* Online data loading (Natural Earth, optional extra layers) with TTL cache and fallbacks.
* Geographic Transformation Engine:
    - Geometric transformation  : rigid relocation, rotation, resize, boundary editing.
    - Geographic transformation : coordinates, neighbours, shared borders, children (cities, rivers).
    - Physical transformation   : terrain edits (the climate/ocean/... effects live in simulation.py).
* Geographic Consistency & Validation (geometry, overlaps, coordinates, terrain, land/ocean).
* Scenario state export/import (consumed by scenarios.py) with undo/redo and diff vs. original Earth.

Conventions
-----------
* Storage CRS is always WGS84 (EPSG:4326), coordinates are (lon, lat) in degrees.
* Areas and distances use a spherical Earth (R = 6371.0088 km) so that rigid relocation preserves them exactly;
overlap areas use an equal-area CRS. Nothing is ever computed in degrees.
* Default relocation mode is a rigid rotation on the sphere: shape and size are preserved exactly.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import pyproj
import shapely
from pyproj import Geod, Transformer
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.ops import split as shapely_split
from shapely.validation import explain_validity, make_valid

try:  # rasterio is optional: only needed for GeoTIFF terrain input
    import rasterio
    from rasterio import features as rio_features
    from rasterio.enums import Resampling
    from affine import Affine
except Exception:  # pragma: no cover
    rasterio = None

logger = logging.getLogger("world_simulator.geographic")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
WGS84 = "EPSG:4326"
DEFAULT_EQUAL_AREA_CRS = "EPSG:6933"
EARTH_RADIUS_M = 6371008.8
EARTH_RADIUS_KM = EARTH_RADIUS_M / 1000.0
WORLD_BOX = box(-180.0, -90.0, 180.0, 90.0)
DEFAULT_LAND_ELEVATION_M = 340.0  # used only when a region has no terrain data

REGION_TYPES = ("country", "city", "continent", "custom")
POLYGON_REGION_TYPES = ("country", "custom")
PARENTED_LAYERS = ("rivers", "lakes")  # reference layers that move together with their country
OVERLAP_POLICIES = ("ask_user", "keep_original", "keep_moved", "merge", "reject")

REGION_COLUMNS = [
    "region_id", "name", "region_type", "parent_id", "continent",
    "centroid_lon", "centroid_lat", "area_km2",
    "elevation_mean_m", "elevation_std_m", "terrain", "climate", "population",
    "properties", "geometry",
]

# Spherical Earth model: a rigid rotation on the sphere then preserves areas and distances exactly.
_geod = Geod(a=EARTH_RADIUS_M, f=0)


# --------------------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------------------
class GeographicError(Exception):
    """Base error for geographic operations."""


class RegionNotFoundError(GeographicError):
    pass


class DataUnavailableError(GeographicError):
    pass


class OperationRejectedError(GeographicError):
    pass


# --------------------------------------------------------------------------------------
# Settings helpers
# --------------------------------------------------------------------------------------
def load_settings(path: str | os.PathLike | None = None) -> dict:
    """Load config/settings.json (path can be overridden with env var SETTINGS_PATH)."""
    p = Path(path or os.getenv("SETTINGS_PATH", "config/settings.json"))
    if not p.exists():
        logger.warning("Settings file %s not found, using built-in defaults", p)
        return {}
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)


def cfg(settings: dict, *keys: str, default: Any = None) -> Any:
    """Safe nested lookup: cfg(settings, 'geographic', 'storage_crs', default='EPSG:4326')."""
    cur: Any = settings
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(obj: Any) -> Any:
    """Convert numpy / pandas / shapely-free values to plain JSON types (NaN -> None)."""
    if obj is None:
        return None
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [jsonable(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(x) for x in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


# --------------------------------------------------------------------------------------
# Validation containers
# --------------------------------------------------------------------------------------
@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    region_ids: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)

    def add(self, severity: str, code: str, message: str, region_ids: Sequence[str] = (), **details: Any) -> None:
        self.issues.append(ValidationIssue(severity, code, message, list(region_ids), details))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return jsonable({
            "ok": self.ok,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "repaired_regions": self.repaired,
            "issues": [asdict(i) for i in self.issues],
        })


@dataclass
class OverlapInfo:
    region_a: str
    region_b: str
    area_km2: float
    baseline_km2: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return tuple(sorted((self.region_a, self.region_b)))  # type: ignore[return-value]


@dataclass
class TransformRecord:
    record_id: str
    timestamp: str
    operation: str
    region_ids: list[str]
    params: dict
    centroid_before: Optional[list[float]] = None
    centroid_after: Optional[list[float]] = None
    shift_km: Optional[float] = None
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Spherical math
# --------------------------------------------------------------------------------------
def wrap_lon(lon: float | np.ndarray) -> float | np.ndarray:
    """Wrap longitude into [-180, 180)."""
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0 if isinstance(lon, np.ndarray) else (lon + 180.0) % 360.0 - 180.0


def lonlat_to_xyz(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    lam, phi = np.radians(lon_deg), np.radians(lat_deg)
    return np.column_stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def xyz_to_lonlat(xyz: np.ndarray) -> np.ndarray:
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    return np.column_stack([lon, lat])


def rotation_about_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix. Positive angle = counter-clockwise seen from outside along +axis."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * k + (1 - math.cos(angle_rad)) * (k @ k)


class SphericalMotion:
    """
    Rigid motion on the sphere: moves `source` to `target` along the great circle, then spins the
    result around `target` by `spin_deg` (positive = counter-clockwise seen from above).
    Shape and size are preserved exactly because it is a 3D rotation of the unit sphere.
    """

    def __init__(self, source: Sequence[float], target: Sequence[float], spin_deg: float = 0.0):
        c = lonlat_to_xyz(np.array([source[0]]), np.array([source[1]]))[0]
        t = lonlat_to_xyz(np.array([target[0]]), np.array([target[1]]))[0]
        axis = np.cross(c, t)
        s, cos_ang = float(np.linalg.norm(axis)), float(np.dot(c, t))
        if s < 1e-12:
            if cos_ang > 0:
                r_move = np.eye(3)
            else:  # antipodal: rotate 180 degrees about any axis perpendicular to c
                perp = np.cross(c, [0.0, 0.0, 1.0])
                if np.linalg.norm(perp) < 1e-6:
                    perp = np.cross(c, [0.0, 1.0, 0.0])
                r_move = rotation_about_axis(perp, math.pi)
        else:
            r_move = rotation_about_axis(axis / s, math.atan2(s, cos_ang))
        r_spin = rotation_about_axis(t, math.radians(spin_deg))
        self.matrix = r_spin @ r_move

    def __call__(self, lonlat: np.ndarray) -> np.ndarray:
        xyz = lonlat_to_xyz(lonlat[:, 0], lonlat[:, 1]) @ self.matrix.T
        return xyz_to_lonlat(xyz)


def geodesic_distance_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km on the spherical Earth model (scalars or numpy arrays)."""
    _, _, d = _geod.inv(lon1, lat1, lon2, lat2)
    return np.asarray(d) / 1000.0 if isinstance(d, (list, np.ndarray)) else d / 1000.0


def destination_point(lon, lat, azimuth_deg: float, distance_km: float):
    """Point reached from (lon, lat) travelling distance_km along a great circle at azimuth_deg (arrays ok)."""
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    az = np.full(lon.shape, float(azimuth_deg))
    dist = np.full(lon.shape, float(distance_km) * 1000.0)
    lon2, lat2, _ = _geod.fwd(lon, lat, az, dist)
    return np.asarray(lon2), np.asarray(lat2)


def haversine_km(lon1: float, lat1: float, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Fast spherical distance from one point to many points."""
    p1, p2 = math.radians(lat1), np.radians(lats)
    dphi, dl = p2 - p1, np.radians(lons) - math.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def flatten(geom) -> Iterator:
    """Yield atomic geometries (Point, LineString, Polygon) from any geometry."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type in ("MultiPoint", "MultiLineString", "MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from flatten(g)
    else:
        yield geom


def clean_polygonal(geom) -> Polygon | MultiPolygon:
    """Repair a geometry and keep polygonal parts only. Returns an empty Polygon if nothing is left."""
    if geom is None or geom.is_empty:
        return Polygon()
    if not geom.is_valid:
        geom = make_valid(geom)
    polys = [p for p in flatten(geom) if p.geom_type == "Polygon" and not p.is_empty]
    if not polys:
        return Polygon()
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def polygon_parts(geom) -> list[Polygon]:
    return [g for g in flatten(geom) if g.geom_type == "Polygon"]


def _fold_to_world(geom, kind: str):
    """
    Fold a geometry drawn in continuous longitude space back into [-180, 180],
    cutting it at the antimeridian. kind: 'poly' or 'line'.
    """
    minx, _, maxx, _ = geom.bounds
    if minx >= -180.0 and maxx <= 180.0:
        return geom
    if kind == "poly" and not geom.is_valid:
        geom = make_valid(geom)
    k_min, k_max = math.floor((minx + 180.0) / 360.0), math.floor((maxx + 180.0) / 360.0)
    parts = []
    for k in range(k_min, k_max + 1):
        clipped = affinity.translate(geom, xoff=-360.0 * k).intersection(WORLD_BOX)
        keep_types = ("Polygon",) if kind == "poly" else ("LineString",)
        parts.extend(g for g in flatten(clipped) if g.geom_type in keep_types and not g.is_empty)
    if not parts:
        return Polygon() if kind == "poly" else LineString()
    if kind == "poly":
        merged = shapely.union_all(parts)
        return clean_polygonal(merged)
    return parts[0] if len(parts) == 1 else MultiLineString(parts)


def _map_ring(coords: np.ndarray, vertex_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Transform a closed ring, unwrap longitudes and close rings that enclose a pole."""
    out = vertex_fn(coords[:, :2])
    lon = np.degrees(np.unwrap(np.radians(out[:, 0])))
    lat = np.clip(out[:, 1], -90.0, 90.0)
    ring = np.column_stack([lon, lat])
    if abs(lon[-1] - lon[0]) > 180.0:  # the ring winds around a pole
        pole = 90.0 if lat.mean() >= 0 else -90.0
        ring = np.vstack([ring, [lon[-1], pole], [lon[0], pole]])
    return ring


def map_geometry(geom, vertex_fn: Callable[[np.ndarray], np.ndarray]):
    """
    Apply a vertex function ((N,2) lon/lat -> (N,2) lon/lat) to any geometry while keeping the result
    valid on the plate carree: longitudes are unwrapped, polar rings are closed and shapes crossing
    the antimeridian are split.
    """
    if geom is None or geom.is_empty:
        return geom
    gt = geom.geom_type
    if gt == "Point":
        x, y = vertex_fn(np.array([[geom.x, geom.y]]))[0]
        return Point(float(wrap_lon(x)), float(np.clip(y, -90, 90)))
    if gt == "LineString":
        out = vertex_fn(np.asarray(geom.coords)[:, :2])
        lon = np.degrees(np.unwrap(np.radians(out[:, 0])))
        return _fold_to_world(LineString(np.column_stack([lon, np.clip(out[:, 1], -90, 90)])), "line")
    if gt == "Polygon":
        ext = _map_ring(np.asarray(geom.exterior.coords), vertex_fn)
        ref = float(ext[:, 0].mean())
        holes = []
        for ring in geom.interiors:
            h = _map_ring(np.asarray(ring.coords), vertex_fn)
            h[:, 0] += 360.0 * round((ref - h[:, 0].mean()) / 360.0)  # align hole with exterior
            holes.append(h)
        return _fold_to_world(Polygon(ext, holes), "poly")
    if gt in ("MultiPoint", "MultiLineString", "MultiPolygon", "GeometryCollection"):
        parts = [map_geometry(g, vertex_fn) for g in geom.geoms]
        if gt == "MultiPolygon":
            polys = [p for part in parts for p in polygon_parts(part)]
            return polys[0] if len(polys) == 1 else MultiPolygon(polys)
        if gt == "MultiLineString":
            lines = [l for part in parts for l in flatten(part)]
            return MultiLineString(lines)
        return GeometryCollection(parts)
    raise GeographicError(f"Unsupported geometry type: {gt}")


def densify(geom, max_segment_deg: float):
    """Insert vertices so that no segment is longer than max_segment_deg (keeps shapes smooth when rotated)."""
    if geom is None or geom.is_empty or geom.geom_type in ("Point", "MultiPoint") or max_segment_deg <= 0:
        return geom
    return shapely.segmentize(geom, max_segment_deg)


def spherical_centroid(geom) -> tuple[float, float]:
    """
    Area-weighted centroid in (lon, lat). Computed in a cylindrical equal-area space after aligning
    parts across the antimeridian, so it behaves for Russia, Fiji, Antarctica, etc.
    """
    atoms = list(flatten(geom))
    if not atoms:
        raise GeographicError("Cannot compute centroid of an empty geometry")
    polys = [g for g in atoms if g.geom_type == "Polygon"]
    lines = [g for g in atoms if g.geom_type == "LineString"]
    chosen = polys or lines or atoms
    ref_atom = max(chosen, key=lambda g: g.area if polys else g.length)
    b = ref_atom.bounds
    ref_lon = (b[0] + b[2]) / 2.0

    def to_cea(c: np.ndarray) -> np.ndarray:
        return np.column_stack([np.radians(c[:, 0]) * EARTH_RADIUS_M, np.sin(np.radians(c[:, 1])) * EARTH_RADIUS_M])

    sw = sx = sy = 0.0
    for g in chosen:
        gb = g.bounds
        shift = 360.0 * round((ref_lon - (gb[0] + gb[2]) / 2.0) / 360.0)
        cea = shapely.transform(affinity.translate(g, xoff=shift), to_cea)
        w = cea.area or cea.length or 1.0
        c = cea.centroid
        sw, sx, sy = sw + w, sx + w * c.x, sy + w * c.y
    lon = float(wrap_lon(math.degrees(sx / sw / EARTH_RADIUS_M)))
    lat = math.degrees(math.asin(max(-1.0, min(1.0, sy / sw / EARTH_RADIUS_M))))
    return lon, lat


def geodesic_area_km2(geom) -> float:
    """Spherical-Earth area in km2 (holes handled)."""
    total = 0.0
    for poly in polygon_parts(geom):
        a, _ = _geod.geometry_area_perimeter(poly)
        total += abs(a)
    return total / 1e6


def geodesic_length_km(geom) -> float:
    total = 0.0
    for g in flatten(geom):
        if g.geom_type == "Polygon":
            g = g.exterior
        if g.geom_type in ("LineString", "LinearRing"):
            total += _geod.geometry_length(g)
    return total / 1000.0


def equal_area_km2(geom, crs: str = DEFAULT_EQUAL_AREA_CRS) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    tr = Transformer.from_crs(WGS84, crs, always_xy=True)
    projected = shapely.transform(geom, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    return float(projected.area) / 1e6


def aeqd_functions(lon0: float, lat0: float):
    """Azimuthal-equidistant forward/inverse helpers centred on (lon0, lat0)."""
    crs = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    fwd = Transformer.from_crs(WGS84, crs, always_xy=True)
    inv = Transformer.from_crs(crs, WGS84, always_xy=True)

    def to_plane(c: np.ndarray) -> np.ndarray:
        x, y = fwd.transform(c[:, 0], c[:, 1])
        return np.column_stack([x, y])

    def to_lonlat(c: np.ndarray) -> np.ndarray:
        x, y = inv.transform(c[:, 0], c[:, 1])
        return np.column_stack([x, y])

    return to_plane, to_lonlat


def classify_terrain(mean_m: Optional[float], std_m: Optional[float]) -> str:
    """Coarse terrain class from mean elevation and elevation spread."""
    if mean_m is None or (isinstance(mean_m, float) and math.isnan(mean_m)):
        return "unknown"
    std = 0.0 if std_m is None or (isinstance(std_m, float) and math.isnan(std_m)) else std_m
    if mean_m >= 3000:
        return "high_mountain"
    if mean_m >= 1500 or std >= 600:
        return "mountain"
    if mean_m >= 800 and std < 300:
        return "plateau"
    if mean_m >= 400 or std >= 250:
        return "hills"
    if mean_m >= 100:
        return "plain"
    return "lowland"


def effective_elevation_m(row: Any, default: float = DEFAULT_LAND_ELEVATION_M) -> float:
    v = row["elevation_mean_m"] if "elevation_mean_m" in row else None
    return default if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# --------------------------------------------------------------------------------------
# Coast / land index (shared with simulation.py)
# --------------------------------------------------------------------------------------
class CoastIndex:
    """Fast land/ocean queries for a set of land polygons: distance to coast, land mask, band fractions."""

    def __init__(self, land_geometries: Sequence, densify_deg: float = 0.5):
        geoms = [g for g in land_geometries if g is not None and not g.is_empty]
        self.land = shapely.union_all(geoms) if geoms else Polygon()
        self._tree: Optional[cKDTree] = None
        if not self.land.is_empty:
            boundary = shapely.segmentize(self.land.boundary, densify_deg)
            xy = shapely.get_coordinates(boundary)
            # drop artificial edges created by cutting polygons at the antimeridian / pole
            keep = (np.abs(np.abs(xy[:, 0]) - 180.0) > 1e-6) & (np.abs(xy[:, 1]) < 89.999)
            xy = xy[keep]
            if len(xy):
                self._tree = cKDTree(lonlat_to_xyz(xy[:, 0], xy[:, 1]))

    def is_land(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        if self.land.is_empty:
            return np.zeros(np.shape(lon), dtype=bool)
        return shapely.contains_xy(self.land, np.asarray(lon, float), np.asarray(lat, float))

    def distance_to_coast_km(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
        if self._tree is None:
            return np.full(lon.shape, np.nan)
        chord, _ = self._tree.query(lonlat_to_xyz(lon, lat))
        return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))

    def land_fraction_by_band(self, n_bands: int = 90, res_deg: float = 1.0) -> np.ndarray:
        """Land fraction in `n_bands` equal-area latitude bands (south -> north)."""
        lats = np.arange(-90 + res_deg / 2, 90, res_deg)
        lons = np.arange(-180 + res_deg / 2, 180, res_deg)
        lon_g, lat_g = np.meshgrid(lons, lats)
        mask = self.is_land(lon_g.ravel(), lat_g.ravel()).reshape(lat_g.shape)
        weights = np.cos(np.radians(lats))
        x_edges = np.linspace(-1.0, 1.0, n_bands + 1)
        band_of_row = np.clip(np.digitize(np.sin(np.radians(lats)), x_edges) - 1, 0, n_bands - 1)
        out = np.zeros(n_bands)
        for b in range(n_bands):
            rows = band_of_row == b
            if rows.any():
                w = weights[rows][:, None] * np.ones((1, len(lons)))
                out[b] = float((mask[rows] * w).sum() / w.sum())
        return out


# --------------------------------------------------------------------------------------
# Online data access with TTL cache
# --------------------------------------------------------------------------------------
class TTLStore:
    """Tiny in-memory LRU cache with per-entry TTL. Stale entries are kept for fallback use."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max_entries
        self._data: "OrderedDict[str, tuple[Any, float]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[tuple[Any, bool]]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            self._data.move_to_end(key)
            value, expires = item
            return value, time.time() < expires

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        with self._lock:
            self._data[key] = (value, time.time() + ttl_seconds)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)


class DataClient:
    """HTTP JSON client: retries, TTL cache, stale-cache and local-file fallbacks, provenance tracking."""

    def __init__(self, settings: dict):
        hc = settings.get("http_client", {})
        self.timeout = hc.get("timeout_seconds", 30)
        self.max_retries = int(hc.get("max_retries", 3))
        self.backoff = float(hc.get("retry_backoff_seconds", 2))
        self.verify = hc.get("verify_ssl", True)
        self.use_fallback = hc.get("fallback_on_failure", True)
        self.headers = {"User-Agent": hc.get("user_agent", "WorldSimulator/0.1")}
        cc = settings.get("cache", {})
        self.default_ttl = float(cc.get("default_ttl_seconds", 3600))
        self.cache = TTLStore(int(cc.get("max_entries", 256)))
        self.provenance: dict[str, dict] = {}
        self.settings = settings

    def get_json(self, url: str, *, source: str = "unknown", ttl_seconds: Optional[float] = None,
                params: Optional[dict] = None, fallback_file: Optional[str | os.PathLike] = None) -> Any:
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        license_ = cfg(self.settings, "data_sources", source, "license", default="see source")
        cached = self.cache.get(key)
        if cached and cached[1]:
            self._note(source, url, "cache", license_)
            return cached[0]
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout, verify=self.verify, headers=self.headers,
                                follow_redirects=True) as client:
                    resp = client.get(url, params=params)
                    resp.raise_for_status()
                    data = resp.json()
                self.cache.set(key, data, ttl)
                self._note(source, url, "live", license_)
                return data
            except Exception as exc:  # network, HTTP or JSON error
                last_err = exc
                logger.warning("Fetch failed (%s, attempt %d/%d): %s", url, attempt + 1, self.max_retries, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (attempt + 1))
        if self.use_fallback:
            if cached:
                self._note(source, url, "stale-cache", license_)
                return cached[0]
            if fallback_file and Path(fallback_file).exists():
                with open(fallback_file, encoding="utf-8") as fh:
                    data = json.load(fh)
                self._note(source, str(fallback_file), "fallback-file", license_)
                return data
        raise DataUnavailableError(f"Could not load {url}: {last_err}")

    def _note(self, source: str, url: str, status: str, license_: str) -> None:
        self.provenance[f"{source}/{url.rstrip('/').rsplit('/', 1)[-1].split('?')[0]}"] = {
            "source": source, "url": url, "status": status, "fetched_at": utc_now(), "license": license_}


# --------------------------------------------------------------------------------------
# Terrain model (optional raster input)
# --------------------------------------------------------------------------------------
class TerrainModel:
    """Elevation raster (xarray DataArray with dims lat, lon) with zonal statistics per geometry."""

    def __init__(self, elevation):  # xarray.DataArray
        if "lat" not in elevation.dims or "lon" not in elevation.dims:
            raise GeographicError("Elevation DataArray must have 'lat' and 'lon' dimensions")
        self.da = elevation.sortby("lat", ascending=False)

    @classmethod
    def from_geotiff(cls, path_or_url: str, decimate: int = 10) -> "TerrainModel":
        """Read a (possibly remote) GeoTIFF, downsampling by `decimate` to keep memory small."""
        if rasterio is None:
            raise GeographicError("rasterio is required to read GeoTIFF files")
        import xarray as xr
        with rasterio.open(path_or_url) as src:
            h, w = max(1, src.height // decimate), max(1, src.width // decimate)
            arr = src.read(1, out_shape=(h, w), resampling=Resampling.average).astype("float32")
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            t = src.transform
            xs = t.c + (np.arange(w) + 0.5) * (t.a * src.width / w)
            ys = t.f + (np.arange(h) + 0.5) * (t.e * src.height / h)
        return cls(xr.DataArray(arr, coords={"lat": ys, "lon": xs}, dims=("lat", "lon"), name="elevation"))

    def sample(self, lon: float, lat: float) -> float:
        return float(self.da.sel(lon=lon, lat=lat, method="nearest"))

    def zonal_stats(self, geom) -> Optional[dict]:
        """Mean/std/min/max elevation (m) inside a polygon, or None if no raster cell falls inside."""
        if rasterio is None or geom is None or geom.is_empty:
            return None
        minx, miny, maxx, maxy = geom.bounds
        sub = self.da.sel(lon=slice(minx - 1, maxx + 1), lat=slice(maxy + 1, miny - 1))
        if sub.sizes["lat"] < 1 or sub.sizes["lon"] < 1:
            return None
        lats, lons = sub["lat"].values, sub["lon"].values
        dx = float(abs(lons[1] - lons[0])) if len(lons) > 1 else 1.0
        dy = float(abs(lats[1] - lats[0])) if len(lats) > 1 else 1.0
        transform = Affine(dx, 0, lons[0] - dx / 2, 0, -dy, lats[0] + dy / 2)
        mask = rio_features.geometry_mask([geom], out_shape=sub.shape, transform=transform, invert=True,
                                        all_touched=True)
        vals = sub.values[mask]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        return {"mean": float(vals.mean()), "std": float(vals.std()), "min": float(vals.min()),
                "max": float(vals.max()), "cells": int(vals.size)}


# --------------------------------------------------------------------------------------
# The geographic engine
# --------------------------------------------------------------------------------------
class GeographicEngine:
    """Owns the shared world state (regions GeoDataFrame) and all geographic modifications."""

    def __init__(self, settings: Optional[dict] = None, client: Optional[DataClient] = None):
        self.settings = settings if settings is not None else load_settings()
        g = self.settings.get("geographic", {})
        self.storage_crs = g.get("storage_crs", WGS84)
        self.equal_area_crs = g.get("equal_area_crs", DEFAULT_EQUAL_AREA_CRS)
        self.default_mode = g.get("default_transform_mode", "rigid_relocation")
        self.densify_deg = float(g.get("geometry_densify_deg", 0.5))
        self.simplify_tol_deg = float(g.get("geometry_simplify_tolerance_deg", 0.01))
        self.scale_limits = g.get("scale_limits", {"min": 0.1, "max": 10.0})
        v = self.settings.get("validation", {})
        self.auto_repair = bool(v.get("auto_repair_geometry", True))
        self.default_overlap_policy = v.get("overlap_policy", "ask_user")
        self.min_overlap_km2 = float(v.get("min_overlap_area_km2", 1.0))
        # Neighbours that already touched on the original Earth may differ by border slivers after a motion.
        self.adjacent_tol_km2 = float(v.get("adjacent_overlap_tolerance_km2", 50.0))
        self.client = client or DataClient(self.settings)

        self._lock = threading.RLock()
        self.regions: gpd.GeoDataFrame = self._empty_regions()
        self.original: gpd.GeoDataFrame = self._empty_regions()
        self.layers: dict[str, gpd.GeoDataFrame] = {}
        self.original_layers: dict[str, gpd.GeoDataFrame] = {}
        self.history: list[dict] = []
        self.version = 0
        self.original_version = 0
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._baseline_overlap: dict[tuple[str, str], float] = {}
        self._accepted_overlaps: set[tuple[str, str]] = set()
        self._coast_cache: dict[tuple[str, int], CoastIndex] = {}
        self.terrain: Optional[TerrainModel] = None

    # ------------------------------------------------------------------ construction helpers
    @staticmethod
    def _empty_regions() -> gpd.GeoDataFrame:
        gdf = gpd.GeoDataFrame({c: [] for c in REGION_COLUMNS}, geometry="geometry", crs=WGS84)
        gdf.index = pd.Index([], dtype=object)
        return gdf

    def _frame_from_rows(self, rows: list[dict]) -> gpd.GeoDataFrame:
        if not rows:
            return self._empty_regions()
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84)
        for col in REGION_COLUMNS:
            if col not in gdf.columns:
                gdf[col] = None
        gdf = gdf[REGION_COLUMNS]
        gdf.index = pd.Index(gdf["region_id"].astype(str).values, dtype=object)
        return gdf

    def _bump(self) -> None:
        self.version += 1
        self._coast_cache.clear()

    # ------------------------------------------------------------------ loading Earth data
    @property
    def loaded(self) -> bool:
        return len(self.original) > 0

    def ensure_loaded(self) -> None:
        if not self.loaded:
            self.load_earth()

    def load_earth(self, detail: str = "110m", include_cities: bool = True, include_rivers: bool = False,
                include_lakes: bool = False) -> dict:
        """Download Natural Earth data and build the unified region model. Replaces the current state."""
        with self._lock:
            ne = cfg(self.settings, "data_sources", "natural_earth", default={})
            base = ne.get("base_url", "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson")
            ds = ne.get("datasets", {})
            ttl = float(ne.get("cache_ttl_hours", 720)) * 3600
            fb_dir = ne.get("fallback_dir")
            key = "countries_detailed" if detail == "50m" else "countries"
            fname = ds.get(key, "ne_110m_admin_0_countries.geojson" if detail != "50m"
                        else "ne_50m_admin_0_countries.geojson")
            fc = self.client.get_json(f"{base}/{fname}", source="natural_earth", ttl_seconds=ttl,
                                    fallback_file=Path(fb_dir) / fname if fb_dir else None)
            rows = self._countries_from_fc(fc)
            if include_cities:
                cname = ds.get("populated_places", "ne_110m_populated_places.geojson")
                try:
                    pfc = self.client.get_json(f"{base}/{cname}", source="natural_earth", ttl_seconds=ttl,
                                            fallback_file=Path(fb_dir) / cname if fb_dir else None)
                    rows += self._cities_from_fc(pfc, {r["region_id"] for r in rows})
                except DataUnavailableError as exc:
                    logger.warning("Cities skipped: %s", exc)
            self.regions = self._frame_from_rows(rows)
            self._assign_missing_parents()
            self._refresh_derived()
            self.layers = {}
            for name, flag in (("rivers", include_rivers), ("lakes", include_lakes)):
                if flag:
                    self.load_layer(name, parented=True)
            self.original = self.regions.copy(deep=True)
            self.original_layers = {k: v.copy(deep=True) for k, v in self.layers.items()}
            self.history, self._undo, self._redo = [], [], []
            self._accepted_overlaps = set()
            self._baseline_overlap = {o.key: o.area_km2 for o in self._compute_overlaps(None, 0.0)}
            self.original_version += 1
            self._bump()
            logger.info("Loaded %d regions (%d polygonal)", len(self.regions), len(self._polygon_ids()))
            return {"regions": len(self.regions), "provenance": dict(self.client.provenance)}

    def load_layer(self, name: str, url: Optional[str] = None, parented: Optional[bool] = None) -> int:
        """
        Load an extra GeoJSON layer (rivers, lakes, plate_boundaries, volcanoes, ...).
        The URL comes from settings.data_sources.natural_earth.datasets[name] unless given.
        Layers named in PARENTED_LAYERS follow their country when it is moved.
        """
        ne = cfg(self.settings, "data_sources", "natural_earth", default={})
        ds = ne.get("datasets", {})
        defaults = {"rivers": "ne_110m_rivers_lake_centerlines.geojson", "lakes": "ne_110m_lakes.geojson"}
        target = url or ds.get(name) or defaults.get(name)
        if not target:
            raise DataUnavailableError(f"No dataset configured for layer '{name}'")
        if not target.startswith("http"):
            target = f"{ne.get('base_url', '')}/{target}"
        fc = self.client.get_json(target, source="natural_earth", ttl_seconds=float(ne.get("cache_ttl_hours", 720)) * 3600)
        rows = []
        for i, feat in enumerate(fc.get("features", [])):
            if not feat.get("geometry"):
                continue
            props = {str(k).lower(): v for k, v in (feat.get("properties") or {}).items()}
            geom = shape(feat["geometry"])
            rows.append({"feature_id": f"{name}_{i}", "name": props.get("name"), "parent_id": None,
                        "properties": jsonable(props), "geometry": geom})
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84) if rows else gpd.GeoDataFrame(
            {"feature_id": [], "name": [], "parent_id": [], "properties": []}, geometry=[], crs=WGS84)
        if parented is None:
            parented = name in PARENTED_LAYERS
        if parented and len(gdf):
            gdf["parent_id"] = self._parents_for(gdf.geometry.values)
        with self._lock:
            self.layers[name] = gdf
            if self.loaded:
                self.original_layers[name] = gdf.copy(deep=True)
            self._bump()
        return len(gdf)

    def attach_terrain(self, terrain: TerrainModel) -> int:
        """Compute elevation statistics per polygonal region from a raster (using the ORIGINAL geometry)."""
        self.ensure_loaded()
        n = 0
        with self._lock:
            self.terrain = terrain
            for rid in self._polygon_ids(self.original):
                stats = terrain.zonal_stats(self.original.at[rid, "geometry"])
                if not stats:
                    continue
                for frame in (self.original, self.regions):
                    if rid in frame.index:
                        frame.at[rid, "elevation_mean_m"] = stats["mean"]
                        frame.at[rid, "elevation_std_m"] = stats["std"]
                        frame.at[rid, "terrain"] = classify_terrain(stats["mean"], stats["std"])
                n += 1
            self.original_version += 1
            self._bump()
        return n

    # ---- Natural Earth parsers
    @staticmethod
    def _upper(props: dict) -> dict:
        return {str(k).upper(): v for k, v in (props or {}).items()}

    def _countries_from_fc(self, fc: dict) -> list[dict]:
        rows, seen = [], set()
        for feat in fc.get("features", []):
            if not feat.get("geometry"):
                continue
            p = self._upper(feat.get("properties"))
            rid = next((str(p[k]) for k in ("ADM0_A3", "ISO_A3_EH", "ISO_A3", "GU_A3") if p.get(k) not in (None, "", "-99")), None)
            rid = rid or re.sub(r"\W+", "_", str(p.get("NAME") or p.get("ADMIN") or uuid.uuid4().hex[:6])).upper()
            base_id, n = rid, 2
            while rid in seen:
                rid, n = f"{base_id}_{n}", n + 1
            seen.add(rid)
            geom = clean_polygonal(shape(feat["geometry"]))
            gdp = p.get("GDP_MD", p.get("GDP_MD_EST"))
            rows.append({
                "region_id": rid, "name": p.get("NAME") or p.get("ADMIN") or rid, "region_type": "country",
                "parent_id": None, "continent": p.get("CONTINENT"),
                "elevation_mean_m": None, "elevation_std_m": None, "terrain": "unknown", "climate": None,
                "population": jsonable(p.get("POP_EST")),
                "properties": jsonable({
                    "iso_a2": p.get("ISO_A2"), "iso_a3": p.get("ISO_A3"), "sovereign": p.get("SOVEREIGNT"),
                    "gdp_musd": gdp, "gdp_year": p.get("GDP_YEAR"), "income_group": p.get("INCOME_GRP"),
                    "region_un": p.get("REGION_UN"), "subregion": p.get("SUBREGION"),
                    "population_year": p.get("POP_YEAR"), "source": "natural_earth",
                }),
                "geometry": geom,
            })
        return rows

    def _cities_from_fc(self, fc: dict, country_ids: set[str]) -> list[dict]:
        rows, seen = [], set()
        for feat in fc.get("features", []):
            if not feat.get("geometry"):
                continue
            p = self._upper(feat.get("properties"))
            name = p.get("NAME") or p.get("NAMEASCII") or "city"
            parent = p.get("ADM0_A3")
            rid = "CITY_" + re.sub(r"\W+", "_", str(p.get("NAMEASCII") or name)).upper()
            base_id, n = rid, 2
            while rid in seen:
                rid, n = f"{base_id}_{n}", n + 1
            seen.add(rid)
            rows.append({
                "region_id": rid, "name": name, "region_type": "city",
                "parent_id": parent if parent in country_ids else None, "continent": None,
                "elevation_mean_m": jsonable(p.get("ELEVATION")), "elevation_std_m": None, "terrain": "unknown",
                "climate": None, "population": jsonable(p.get("POP_MAX")),
                "properties": jsonable({"feature_class": p.get("FEATURECLA"), "country": p.get("ADM0NAME"),
                                        "is_capital": "capital" in str(p.get("FEATURECLA", "")).lower(),
                                        "source": "natural_earth"}),
                "geometry": shape(feat["geometry"]),
            })
        return rows

    # ------------------------------------------------------------------ small accessors
    def _polygon_ids(self, frame: Optional[gpd.GeoDataFrame] = None) -> list[str]:
        f = self.regions if frame is None else frame
        return list(f.index[f["region_type"].isin(POLYGON_REGION_TYPES)])

    def polygon_regions(self, frame: Optional[gpd.GeoDataFrame] = None) -> gpd.GeoDataFrame:
        f = self.regions if frame is None else frame
        return f[f["region_type"].isin(POLYGON_REGION_TYPES) & ~f.geometry.is_empty]

    def get(self, region_id: str) -> pd.Series:
        if region_id not in self.regions.index:
            raise RegionNotFoundError(f"Unknown region '{region_id}'")
        return self.regions.loc[region_id]

    def geometry_of(self, region_id: str):
        return self.get(region_id).geometry

    def _resolve_ids(self, selection: str | Sequence[str], include_continents: bool = True) -> list[str]:
        """Accept a region id, a list of ids or a continent name (-> all countries on it)."""
        items = [selection] if isinstance(selection, str) else list(selection)
        out: list[str] = []
        for it in items:
            if it in self.regions.index:
                out.append(it)
            elif include_continents and (self.regions["continent"] == it).any():
                out.extend(self.regions.index[(self.regions["continent"] == it)
                                            & self.regions["region_type"].isin(POLYGON_REGION_TYPES)])
            else:
                raise RegionNotFoundError(f"Unknown region or continent '{it}'")
        if not out:
            raise RegionNotFoundError("Empty selection")
        return list(dict.fromkeys(out))

    def summary(self, region_id: str) -> dict:
        r = self.get(region_id)
        return jsonable({
            "region_id": region_id, "name": r["name"], "region_type": r["region_type"], "parent_id": r["parent_id"],
            "continent": r["continent"], "centroid": [r["centroid_lon"], r["centroid_lat"]],
            "area_km2": r["area_km2"], "population": r["population"], "terrain": r["terrain"],
            "elevation_mean_m": r["elevation_mean_m"], "climate": r["climate"],
        })

    def list_regions(self, region_type: Optional[str] = None, continent: Optional[str] = None,
                    name_contains: Optional[str] = None,
                    bbox: Optional[Sequence[float]] = None) -> list[dict]:
        f = self.regions
        if region_type:
            f = f[f["region_type"] == region_type]
        if continent:
            f = f[f["continent"] == continent]
        if name_contains:
            f = f[f["name"].astype(str).str.contains(name_contains, case=False, na=False)]
        if bbox:
            f = f[f.geometry.intersects(box(*bbox))]
        return [self.summary(i) for i in f.index]

    def select_at_point(self, lon: float, lat: float, region_types: Sequence[str] = POLYGON_REGION_TYPES) -> Optional[str]:
        f = self.regions[self.regions["region_type"].isin(region_types)]
        hits = f.index[f.geometry.contains(Point(lon, lat))]
        return str(hits[0]) if len(hits) else None

    def continents(self) -> dict[str, list[str]]:
        f = self.polygon_regions()
        return {c: list(g.index) for c, g in f.groupby("continent") if c}

    # ------------------------------------------------------------------ derived columns
    def _refresh_derived(self, ids: Optional[Iterable[str]] = None) -> None:
        targets = list(self.regions.index) if ids is None else [i for i in ids if i in self.regions.index]
        for rid in targets:
            geom = self.regions.at[rid, "geometry"]
            if geom is None or geom.is_empty:
                self.regions.at[rid, "centroid_lon"] = np.nan
                self.regions.at[rid, "centroid_lat"] = np.nan
                self.regions.at[rid, "area_km2"] = 0.0
                continue
            lon, lat = spherical_centroid(geom)
            self.regions.at[rid, "centroid_lon"] = lon
            self.regions.at[rid, "centroid_lat"] = lat
            self.regions.at[rid, "area_km2"] = geodesic_area_km2(geom) if self.regions.at[rid, "region_type"] in POLYGON_REGION_TYPES else 0.0

    def _parents_for(self, geoms: Sequence) -> list[Optional[str]]:
        polys = self.polygon_regions()
        if polys.empty:
            return [None] * len(geoms)
        tree = shapely.STRtree(polys.geometry.values)
        ids = list(polys.index)
        out: list[Optional[str]] = []
        for g in geoms:
            if g is None or g.is_empty:
                out.append(None)
                continue
            rp = g.representative_point()
            hit = tree.query(rp, predicate="within")
            if len(hit):
                out.append(ids[int(hit[0])])
            else:
                j = int(tree.nearest(rp))
                out.append(ids[j] if polys.geometry.values[j].distance(rp) < 3.0 else None)
        return out

    def _assign_missing_parents(self) -> None:
        orphan = self.regions.index[(self.regions["region_type"] == "city") & self.regions["parent_id"].isna()]
        if len(orphan):
            parents = self._parents_for([self.regions.at[i, "geometry"] for i in orphan])
            for rid, par in zip(orphan, parents):
                self.regions.at[rid, "parent_id"] = par

    def _children_of(self, ids: Iterable[str]) -> list[str]:
        ids = set(ids)
        mask = self.regions["parent_id"].isin(ids) & ~self.regions.index.isin(ids)
        return list(self.regions.index[mask])

    # ------------------------------------------------------------------ undo / redo
    def _snapshot(self) -> dict:
        return {
            "regions": self.regions.copy(deep=True),
            "layers": {k: v.copy(deep=True) for k, v in self.layers.items()},
            "history": list(self.history),
            "accepted": set(self._accepted_overlaps),
        }

    def _restore(self, snap: dict) -> None:
        self.regions = snap["regions"]
        self.layers = snap["layers"]
        self.history = snap["history"]
        self._accepted_overlaps = snap["accepted"]
        self._bump()

    def _commit(self, before: dict) -> None:
        self._undo.append(before)
        self._undo = self._undo[-25:]
        self._redo.clear()
        self._bump()

    def undo(self) -> bool:
        with self._lock:
            if not self._undo:
                return False
            self._redo.append(self._snapshot())
            self._restore(self._undo.pop())
            return True

    def redo(self) -> bool:
        with self._lock:
            if not self._redo:
                return False
            self._undo.append(self._snapshot())
            self._restore(self._redo.pop())
            return True

    def reset_to_original(self) -> None:
        """Reset to the original Earth (the scenario 'Reset to Original Earth' feature)."""
        with self._lock:
            self.ensure_loaded()
            before = self._snapshot()
            self.regions = self.original.copy(deep=True)
            self.layers = {k: v.copy(deep=True) for k, v in self.original_layers.items()}
            self.history, self._accepted_overlaps = [], set()
            self._commit(before)

    def _record(self, operation: str, ids: list[str], params: dict, before_c: Optional[tuple], notes: Optional[list[str]] = None) -> dict:
        after_c = None
        shift = None
        live = [i for i in ids if i in self.regions.index and not self.regions.at[i, "geometry"].is_empty]
        if live:
            after_c = spherical_centroid(shapely.GeometryCollection([self.regions.at[i, "geometry"] for i in live]))
            if before_c:
                shift = float(geodesic_distance_km(before_c[0], before_c[1], after_c[0], after_c[1]))
        rec = TransformRecord(uuid.uuid4().hex[:10], utc_now(), operation, ids, jsonable(params),
                            list(before_c) if before_c else None, list(after_c) if after_c else None, shift, notes or [])
        d = jsonable(asdict(rec))
        self.history.append(d)
        return d

    def _group_centroid(self, ids: Sequence[str]) -> tuple[float, float]:
        geoms = [self.regions.at[i, "geometry"] for i in ids if not self.regions.at[i, "geometry"].is_empty]
        if not geoms:
            raise GeographicError("Selected regions have no geometry")
        return spherical_centroid(shapely.GeometryCollection(geoms))

    # ------------------------------------------------------------------ geometric transformations
    def _apply_vertex_fn(self, ids: Sequence[str], vertex_fn: Callable[[np.ndarray], np.ndarray],
                        move_children: bool = True) -> list[str]:
        """Apply a vertex function to regions, their children (cities) and parented layers (rivers, lakes)."""
        targets = list(ids) + (self._children_of(ids) if move_children else [])
        for rid in targets:
            geom = self.regions.at[rid, "geometry"]
            if geom.is_empty:
                continue
            self.regions.at[rid, "geometry"] = map_geometry(densify(geom, self.densify_deg), vertex_fn)
        if move_children:
            idset = set(ids)
            for name, gdf in self.layers.items():
                if "parent_id" not in gdf.columns:
                    continue
                for idx in gdf.index[gdf["parent_id"].isin(idset)]:
                    gdf.at[idx, "geometry"] = map_geometry(densify(gdf.at[idx, "geometry"], self.densify_deg), vertex_fn)
        self._refresh_derived(targets)
        return targets

    def relocate(self, selection: str | Sequence[str], target_lon: float, target_lat: float,
                rotation_deg: float = 0.0, move_children: bool = True,
                overlap_policy: Optional[str] = None) -> dict:
        """
        Rigid relocation: the group's centroid is moved to (target_lon, target_lat) along a great circle and
        optionally spun by rotation_deg. Several regions (or a continent name) move as one rigid body.
        """
        if not (-90 <= target_lat <= 90):
            raise GeographicError("target_lat must be within [-90, 90]")
        target_lon = float(wrap_lon(target_lon))
        ids = self._resolve_ids(selection)
        with self._lock:
            pivot = self._group_centroid(ids)
            motion = SphericalMotion(pivot, (target_lon, target_lat), rotation_deg)
            params = {"mode": "rigid_relocation", "target": [target_lon, target_lat], "rotation_deg": rotation_deg,
                    "move_children": move_children, "overlap_policy": overlap_policy or self.default_overlap_policy}
            return self._run_modification("relocate", ids, params, lambda: self._apply_vertex_fn(ids, motion, move_children),
                                        pivot, overlap_policy)

    def set_coordinates(self, selection: str | Sequence[str], lon: float, lat: float, **kwargs: Any) -> dict:
        """Alias of relocate(): place the selection's centroid at the given coordinates."""
        return self.relocate(selection, lon, lat, **kwargs)

    def rotate(self, selection: str | Sequence[str], degrees: float, overlap_policy: Optional[str] = None) -> dict:
        """Spin the selection around its own centroid (positive = counter-clockwise)."""
        ids = self._resolve_ids(selection)
        with self._lock:
            pivot = self._group_centroid(ids)
            motion = SphericalMotion(pivot, pivot, degrees)
            return self._run_modification("rotate", ids, {"degrees": degrees}, lambda: self._apply_vertex_fn(ids, motion),
                                        pivot, overlap_policy)

    def resize(self, selection: str | Sequence[str], scale: Optional[float] = None, area_factor: Optional[float] = None,
            overlap_policy: Optional[str] = None) -> dict:
        """Scale the selection about its centroid (linear `scale`, or `area_factor` = scale**2)."""
        if (scale is None) == (area_factor is None):
            raise GeographicError("Provide exactly one of scale or area_factor")
        factor = float(scale if scale is not None else math.sqrt(area_factor))  # type: ignore[arg-type]
        lo, hi = self.scale_limits.get("min", 0.1), self.scale_limits.get("max", 10.0)
        if not (lo <= factor <= hi):
            raise GeographicError(f"Scale factor must be within [{lo}, {hi}]")
        ids = self._resolve_ids(selection)
        with self._lock:
            pivot = self._group_centroid(ids)
            coords = np.vstack([shapely.get_coordinates(self.regions.at[i, "geometry"]) for i in ids])
            reach = float(haversine_km(pivot[0], pivot[1], coords[:, 0], coords[:, 1]).max()) * factor
            if reach > 19000:
                raise GeographicError(f"Scaled selection would reach {reach:,.0f} km from its centre (limit 19,000 km)")
            to_plane, to_lonlat = aeqd_functions(*pivot)
            fn = lambda c: to_lonlat(to_plane(c) * factor)
            return self._run_modification("resize", ids, {"scale": factor}, lambda: self._apply_vertex_fn(ids, fn),
                                        pivot, overlap_policy)

    # ------------------------------------------------------------------ boundary / coastline editing
    def replace_geometry(self, region_id: str, geometry_geojson: dict, overlap_policy: Optional[str] = None) -> dict:
        """Replace a region boundary with a new GeoJSON Polygon/MultiPolygon (lon/lat)."""
        new_geom = clean_polygonal(shape(geometry_geojson))
        if new_geom.is_empty:
            raise GeographicError("Geometry is empty or not polygonal")
        self._check_coordinates(new_geom)
        with self._lock:
            self.get(region_id)
            before_c = self._group_centroid([region_id])

            def apply() -> list[str]:
                self.regions.at[region_id, "geometry"] = new_geom
                self._refresh_derived([region_id])
                return [region_id]

            return self._run_modification("replace_geometry", [region_id], {}, apply, before_c, overlap_policy)

    def edit_geometry(self, region_id: str, operation: str, polygon_geojson: dict,
                    overlap_policy: Optional[str] = None) -> dict:
        """Add land (union), remove land (difference) or crop (intersection) with a GeoJSON polygon."""
        if operation not in ("union", "difference", "intersection"):
            raise GeographicError("operation must be union, difference or intersection")
        other = clean_polygonal(shape(polygon_geojson))
        if other.is_empty:
            raise GeographicError("Edit polygon is empty or not polygonal")
        with self._lock:
            geom = self.geometry_of(region_id)
            before_c = self._group_centroid([region_id])
            result = clean_polygonal(getattr(geom, operation)(other))
            if result.is_empty:
                raise GeographicError("Edit would delete the whole region; use remove_region() instead")

            def apply() -> list[str]:
                self.regions.at[region_id, "geometry"] = result
                self._refresh_derived([region_id])
                return [region_id]

            return self._run_modification(f"edit_{operation}", [region_id], {}, apply, before_c, overlap_policy)

    def buffer_region(self, region_id: str, distance_km: float, overlap_policy: Optional[str] = None) -> dict:
        """Grow (positive) or shrink (negative) a region's coastline/boundary by a distance in km."""
        with self._lock:
            geom = self.geometry_of(region_id)
            pivot = self._group_centroid([region_id])
            to_plane, to_lonlat = aeqd_functions(*pivot)
            projected = shapely.transform(densify(geom, self.densify_deg), to_plane)
            buffered = projected.buffer(distance_km * 1000.0, quad_segs=8)
            if buffered.is_empty:
                raise GeographicError("Buffer removed the entire region")
            new_geom = clean_polygonal(map_geometry(buffered, to_lonlat))

            def apply() -> list[str]:
                self.regions.at[region_id, "geometry"] = new_geom
                self._refresh_derived([region_id])
                return [region_id]

            return self._run_modification("buffer", [region_id], {"distance_km": distance_km}, apply, pivot, overlap_policy)

    def smooth_coastline(self, region_id: str, tolerance_km: float = 5.0) -> dict:
        """Simplify the boundary (Douglas-Peucker, topology preserving). tolerance_km ~ degrees * 111."""
        with self._lock:
            geom = self.geometry_of(region_id)
            pivot = self._group_centroid([region_id])
            new_geom = clean_polygonal(geom.simplify(tolerance_km / 111.0, preserve_topology=True))

            def apply() -> list[str]:
                self.regions.at[region_id, "geometry"] = new_geom
                self._refresh_derived([region_id])
                return [region_id]

            return self._run_modification("smooth_coastline", [region_id], {"tolerance_km": tolerance_km}, apply, pivot, "keep_original")

    # ------------------------------------------------------------------ terrain modification
    def modify_terrain(self, selection: str | Sequence[str], elevation_offset_m: float = 0.0,
                    elevation_scale: float = 1.0, terrain: Optional[str] = None) -> dict:
        """Raise/lower or exaggerate/flatten a region's terrain: mean = mean * scale + offset, std *= scale."""
        ids = [i for i in self._resolve_ids(selection) if self.regions.at[i, "region_type"] in POLYGON_REGION_TYPES]
        if not ids:
            raise GeographicError("Terrain edits apply to country/custom regions")
        if elevation_scale < 0:
            raise GeographicError("elevation_scale must be >= 0")
        with self._lock:
            before = self._snapshot()
            for rid in ids:
                base = effective_elevation_m(self.regions.loc[rid])
                std = self.regions.at[rid, "elevation_std_m"]
                std = 0.0 if std is None or (isinstance(std, float) and math.isnan(std)) else float(std)
                new_mean, new_std = base * elevation_scale + elevation_offset_m, std * elevation_scale
                self.regions.at[rid, "elevation_mean_m"] = new_mean
                self.regions.at[rid, "elevation_std_m"] = new_std
                self.regions.at[rid, "terrain"] = terrain or classify_terrain(new_mean, new_std)
                props = dict(self.regions.at[rid, "properties"] or {})
                props.setdefault("terrain_edits", []).append(
                    {"offset_m": elevation_offset_m, "scale": elevation_scale, "at": utc_now()})
                self.regions.at[rid, "properties"] = props
            rec = self._record("modify_terrain", ids, {"offset_m": elevation_offset_m, "scale": elevation_scale}, None)
            self._commit(before)
            report = self.validate(ids, check_overlaps=False)
            return {"committed": True, "record": rec, "validation": report.to_dict()}

    # ------------------------------------------------------------------ create / remove / merge / split
    def create_custom_region(self, name: str, geometry_geojson: dict, region_type: str = "custom",
                            continent: Optional[str] = None, population: float = 0,
                            elevation_mean_m: Optional[float] = None, elevation_std_m: Optional[float] = None,
                            properties: Optional[dict] = None, overlap_policy: Optional[str] = None) -> dict:
        """Create a brand-new landmass / region from a GeoJSON polygon."""
        geom = clean_polygonal(shape(geometry_geojson))
        if geom.is_empty:
            raise GeographicError("Geometry is empty or not polygonal")
        self._check_coordinates(geom)
        slug = re.sub(r"\W+", "_", name).upper()[:20] or "REGION"
        with self._lock:
            rid = f"CUSTOM_{slug}_{uuid.uuid4().hex[:4].upper()}"
            row = {"region_id": rid, "name": name, "region_type": region_type if region_type in POLYGON_REGION_TYPES else "custom",
                "parent_id": None, "continent": continent, "elevation_mean_m": elevation_mean_m,
                "elevation_std_m": elevation_std_m, "terrain": classify_terrain(elevation_mean_m, elevation_std_m),
                "climate": None, "population": population, "properties": jsonable(properties or {"source": "user"}),
                "geometry": geom}

            def apply() -> list[str]:
                new = self._frame_from_rows([row])
                self.regions = pd.concat([self.regions, new])
                self.regions = gpd.GeoDataFrame(self.regions, geometry="geometry", crs=WGS84)
                self._refresh_derived([rid])
                return [rid]

            res = self._run_modification("create_region", [rid], {"name": name}, apply, None, overlap_policy)
            res["region_id"] = rid
            return res

    def add_city(self, name: str, lon: float, lat: float, population: float = 0,
                parent_id: Optional[str] = None, properties: Optional[dict] = None) -> str:
        """Add a point feature (city). Parent country is detected from its position when not given."""
        with self._lock:
            before = self._snapshot()
            slug = re.sub(r"\W+", "_", name).upper()
            rid = f"CITY_{slug}_{uuid.uuid4().hex[:4].upper()}"
            pt = Point(float(wrap_lon(lon)), lat)
            parent = parent_id or self._parents_for([pt])[0]
            row = {"region_id": rid, "name": name, "region_type": "city", "parent_id": parent, "continent": None,
                "elevation_mean_m": None, "elevation_std_m": None, "terrain": "unknown", "climate": None,
                "population": population, "properties": jsonable(properties or {"source": "user"}), "geometry": pt}
            self.regions = gpd.GeoDataFrame(pd.concat([self.regions, self._frame_from_rows([row])]), geometry="geometry", crs=WGS84)
            self._refresh_derived([rid])
            self._record("add_city", [rid], {"name": name, "lon": lon, "lat": lat}, None)
            self._commit(before)
            return rid

    def remove_region(self, region_id: str, include_children: bool = True) -> dict:
        """Remove a region (and by default its cities / rivers / lakes)."""
        with self._lock:
            self.get(region_id)
            before = self._snapshot()
            drop = [region_id] + (self._children_of([region_id]) if include_children else [])
            self.regions = self.regions.drop(index=drop)
            if include_children:
                for name, gdf in self.layers.items():
                    if "parent_id" in gdf.columns:
                        self.layers[name] = gdf[gdf["parent_id"] != region_id]
            else:
                self.regions.loc[self.regions["parent_id"] == region_id, "parent_id"] = None
            rec = self._record("remove_region", [region_id], {"removed": drop}, None)
            self._commit(before)
            return {"committed": True, "removed": drop, "record": rec}

    def merge_regions(self, region_ids: Sequence[str], name: Optional[str] = None, new_id: Optional[str] = None) -> dict:
        """Merge several polygonal regions into one (population summed, elevation area-weighted)."""
        ids = self._resolve_ids(list(region_ids), include_continents=False)
        if len(ids) < 2:
            raise GeographicError("Select at least two regions to merge")
        with self._lock:
            sub = self.regions.loc[ids]
            if not sub["region_type"].isin(POLYGON_REGION_TYPES).all():
                raise GeographicError("Only country/custom regions can be merged")
            before = self._snapshot()
            geom = clean_polygonal(shapely.union_all(list(sub.geometry)))
            areas = sub["area_km2"].astype(float).values
            elev = np.array([effective_elevation_m(sub.iloc[k]) if not pd.isna(sub.iloc[k]["elevation_mean_m"]) else np.nan for k in range(len(sub))])
            valid = ~np.isnan(elev)
            mean_el = float(np.average(elev[valid], weights=areas[valid])) if valid.any() and areas[valid].sum() > 0 else None
            nid = new_id or f"MERGED_{uuid.uuid4().hex[:6].upper()}"
            props = {"merged_from": ids, "source": "user_merge"}
            row = {"region_id": nid, "name": name or " + ".join(str(n) for n in sub["name"]), "region_type": "custom",
                "parent_id": None, "continent": sub["continent"].mode().iloc[0] if sub["continent"].notna().any() else None,
                "elevation_mean_m": mean_el, "elevation_std_m": None, "terrain": classify_terrain(mean_el, None),
                "climate": None, "population": float(pd.to_numeric(sub["population"], errors="coerce").fillna(0).sum()),
                "properties": props, "geometry": geom}
            self.regions.loc[self.regions["parent_id"].isin(ids), "parent_id"] = nid
            for gdf in self.layers.values():
                if "parent_id" in gdf.columns:
                    gdf.loc[gdf["parent_id"].isin(ids), "parent_id"] = nid
            self.regions = self.regions.drop(index=ids)
            self.regions = gpd.GeoDataFrame(pd.concat([self.regions, self._frame_from_rows([row])]), geometry="geometry", crs=WGS84)
            self._refresh_derived([nid])
            rec = self._record("merge_regions", [nid], {"merged": ids}, None)
            self._commit(before)
            return {"committed": True, "region_id": nid, "record": rec}

    def split_region(self, region_id: str, line_coords: Sequence[Sequence[float]],
                    names: Optional[Sequence[str]] = None) -> dict:
        """Split a region along a polyline [[lon, lat], ...]. Population is shared by area; cities by position."""
        with self._lock:
            row = self.get(region_id)
            if row["region_type"] not in POLYGON_REGION_TYPES:
                raise GeographicError("Only country/custom regions can be split")
            pieces = [p for p in flatten(shapely_split(row.geometry, LineString(line_coords))) if p.geom_type == "Polygon"]
            if len(pieces) < 2:
                raise GeographicError("The cut line does not divide the region")
            before = self._snapshot()
            total = sum(geodesic_area_km2(p) for p in pieces) or 1.0
            new_rows, new_ids = [], []
            for k, piece in enumerate(pieces):
                share = geodesic_area_km2(piece) / total
                nid = f"{region_id}_P{k + 1}"
                new_ids.append(nid)
                pop = pd.to_numeric(row["population"], errors="coerce")
                new_rows.append({
                    "region_id": nid, "name": (names[k] if names and k < len(names) else f"{row['name']} ({k + 1})"),
                    "region_type": "custom", "parent_id": None, "continent": row["continent"],
                    "elevation_mean_m": row["elevation_mean_m"], "elevation_std_m": row["elevation_std_m"],
                    "terrain": row["terrain"], "climate": row["climate"],
                    "population": None if pd.isna(pop) else float(pop) * share,
                    "properties": {**(row["properties"] or {}), "split_from": region_id}, "geometry": clean_polygonal(piece)})
            kids = self._children_of([region_id])
            for kid in kids:
                pt = self.regions.at[kid, "geometry"]
                for nid, nr in zip(new_ids, new_rows):
                    if nr["geometry"].contains(pt) or nr["geometry"].distance(pt) < 1e-9:
                        self.regions.at[kid, "parent_id"] = nid
                        break
                else:
                    self.regions.at[kid, "parent_id"] = new_ids[0]
            self.regions = self.regions.drop(index=[region_id])
            self.regions = gpd.GeoDataFrame(pd.concat([self.regions, self._frame_from_rows(new_rows)]), geometry="geometry", crs=WGS84)
            self._refresh_derived(new_ids)
            rec = self._record("split_region", new_ids, {"from": region_id}, None)
            self._commit(before)
            return {"committed": True, "region_ids": new_ids, "record": rec}

    # ------------------------------------------------------------------ neighbours & coast
    def neighbors(self, region_id: str, max_gap_km: float = 0.0) -> list[dict]:
        """Regions that touch (or lie within max_gap_km of) the given region, with shared border length."""
        geom = self.geometry_of(region_id)
        out = []
        pool = self.polygon_regions()
        grown = geom.buffer(max_gap_km / 111.0) if max_gap_km > 0 else geom
        for rid in pool.index[pool.geometry.intersects(grown)]:
            if rid == region_id:
                continue
            other = pool.at[rid, "geometry"]
            shared = geom.boundary.intersection(other.boundary)
            out.append({"region_id": rid, "name": pool.at[rid, "name"], "shared_border_km": geodesic_length_km(shared),
                        "overlap_km2": equal_area_km2(geom.intersection(other), self.equal_area_crs)})
        return jsonable(sorted(out, key=lambda d: -d["shared_border_km"]))

    def coast_index(self, which: str = "current") -> CoastIndex:
        """Cached CoastIndex for the current or original land polygons."""
        key = (which, self.version if which == "current" else self.original_version)
        if key not in self._coast_cache:
            frame = self.regions if which == "current" else self.original
            self._coast_cache[key] = CoastIndex(list(self.polygon_regions(frame).geometry), self.densify_deg)
        return self._coast_cache[key]

    def distance_to_coast_km(self, lon: float, lat: float) -> float:
        return float(self.coast_index().distance_to_coast_km(np.array([lon]), np.array([lat]))[0])

    # ------------------------------------------------------------------ overlaps
    def _compute_overlaps(self, ids: Optional[Sequence[str]], min_km2: float) -> list[OverlapInfo]:
        pool = self.polygon_regions()
        if len(pool) < 2:
            return []
        geoms, pool_ids = pool.geometry.values, list(pool.index)
        tree = shapely.STRtree(geoms)
        idset = set(ids) if ids is not None else None
        seen, out = set(), []
        scan = [pool_ids.index(i) for i in ids if i in pool_ids] if ids is not None else range(len(pool_ids))
        for i in scan:
            for j in tree.query(geoms[i], predicate="intersects"):
                a, b = pool_ids[i], pool_ids[int(j)]
                if a == b:
                    continue
                if idset is not None and a in idset and b in idset:
                    continue  # rigid group members cannot newly overlap each other
                key = tuple(sorted((a, b)))
                if key in seen:
                    continue
                seen.add(key)
                inter = geoms[i].intersection(geoms[int(j)])
                area = equal_area_km2(clean_polygonal(inter), self.equal_area_crs)
                if area >= min_km2:
                    out.append(OverlapInfo(a, b, area, self._baseline_overlap.get(key, 0.0)))  # type: ignore[arg-type]
        return out

    def find_overlaps(self, ids: Optional[Sequence[str]] = None) -> list[dict]:
        """New (or grown) overlaps between polygonal regions, excluding accepted shared zones."""
        res = []
        for o in self._compute_overlaps(ids, 0.0):
            if o.key in self._accepted_overlaps:
                continue
            tol = self.adjacent_tol_km2 if o.key in self._baseline_overlap else self.min_overlap_km2
            if o.area_km2 - o.baseline_km2 >= tol:
                res.append(jsonable(asdict(o)))
        return res

    def _flag_if_erased(self, rid: str, by: str) -> None:
        """Mark a region whose whole area was consumed by an overlap resolution."""
        geom = self.regions.at[rid, "geometry"]
        if geom.is_empty or geodesic_area_km2(geom) < 1.0:     # also drops sliver remnants
            self.regions.at[rid, "geometry"] = Polygon()
            props = dict(self.regions.at[rid, "properties"] or {})
            props["erased_by"] = by
            self.regions.at[rid, "properties"] = props

    def _resolve_overlaps(self, policy: str, moved: Sequence[str], overlaps: list[dict]) -> list[str]:
        notes: list[str] = []
        moved_set = set(moved)
        if policy == "keep_original":      # existing regions win, moved regions are clipped
            for rid in moved:
                others = [self.regions.at[o["region_b" if o["region_a"] == rid else "region_a"], "geometry"]
                        for o in overlaps if rid in (o["region_a"], o["region_b"])]
                if others:
                    self.regions.at[rid, "geometry"] = clean_polygonal(self.regions.at[rid, "geometry"].difference(shapely.union_all(others)))
                    notes.append(f"{rid} clipped by {len(others)} existing region(s)")
                    self._flag_if_erased(rid, "existing regions")
        elif policy == "keep_moved":       # moved regions win, existing regions are clipped
            for o in overlaps:
                other = o["region_b"] if o["region_a"] in moved_set else o["region_a"]
                mover = o["region_a"] if o["region_a"] in moved_set else o["region_b"]
                if other in moved_set:
                    continue
                self.regions.at[other, "geometry"] = clean_polygonal(self.regions.at[other, "geometry"].difference(self.regions.at[mover, "geometry"]))
                notes.append(f"{other} clipped by {mover}")
                self._flag_if_erased(other, mover)
            self._refresh_derived({o["region_a"] for o in overlaps} | {o["region_b"] for o in overlaps})
        elif policy == "merge":            # overlap becomes an intentionally shared zone
            for o in overlaps:
                key = tuple(sorted((o["region_a"], o["region_b"])))
                self._accepted_overlaps.add(key)  # type: ignore[arg-type]
                for rid in key:
                    props = dict(self.regions.at[rid, "properties"] or {})
                    props.setdefault("shared_zones", []).append({"with": [k for k in key if k != rid][0], "area_km2": o["area_km2"]})
                    self.regions.at[rid, "properties"] = props
                notes.append(f"shared zone {key[0]}/{key[1]} ({o['area_km2']:.0f} km2)")
        self._refresh_derived(moved)
        return notes

    def _run_modification(self, operation: str, ids: list[str], params: dict, apply: Callable[[], list[str]],
                        pivot: Optional[tuple[float, float]], overlap_policy: Optional[str]) -> dict:
        """
        Common pipeline: snapshot -> apply -> validate -> overlap decision -> commit or roll back.
        With policy 'ask_user' (default) a conflicting change is NOT committed; the caller gets the options.
        """
        policy = overlap_policy or self.default_overlap_policy
        if policy not in OVERLAP_POLICIES:
            raise GeographicError(f"overlap_policy must be one of {OVERLAP_POLICIES}")
        before = self._snapshot()
        try:
            touched = apply()
            polygon_touched = [i for i in touched if self.regions.at[i, "region_type"] in POLYGON_REGION_TYPES]
            report = self.validate(polygon_touched, check_overlaps=False)
            overlaps = self.find_overlaps(polygon_touched) if cfg(self.settings, "validation", "check_polygon_overlap", default=True) else []
            if overlaps and policy in ("ask_user", "reject"):
                self._restore(before)
                return {"committed": False, "requires_decision": policy == "ask_user", "rejected": policy == "reject",
                        "overlaps": overlaps, "options": [p for p in OVERLAP_POLICIES if p not in ("ask_user",)],
                        "message": "The change overlaps existing regions. Choose keep_original, keep_moved, merge or reject."}
            notes = self._resolve_overlaps(policy, polygon_touched, overlaps) if overlaps else []
            for rid in polygon_touched:  # keep terrain class coherent after any edit
                if self.regions.at[rid, "region_type"] == "custom" and self.regions.at[rid, "terrain"] in (None, "unknown"):
                    self.regions.at[rid, "terrain"] = classify_terrain(self.regions.at[rid, "elevation_mean_m"], self.regions.at[rid, "elevation_std_m"])
            rec = self._record(operation, ids, params, pivot, notes)
            self._commit(before)
            return {"committed": True, "record": rec, "overlaps_resolved": overlaps, "validation": report.to_dict(),
                    "regions": [self.summary(i) for i in polygon_touched[:50]]}
        except Exception:
            self._restore(before)
            raise

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _check_coordinates(geom) -> None:
        if geom is None or geom.is_empty:
            return
        xy = shapely.get_coordinates(geom)
        if not np.isfinite(xy).all():
            raise GeographicError("Geometry contains non-finite coordinates")
        if (np.abs(xy[:, 0]) > 180.0 + 1e-9).any() or (np.abs(xy[:, 1]) > 90.0 + 1e-9).any():
            raise GeographicError("Coordinates must be lon in [-180, 180] and lat in [-90, 90] (EPSG:4326)")

    def validate(self, region_ids: Optional[Sequence[str]] = None, check_overlaps: bool = True) -> ValidationReport:
        """Run the consistency checks (geometry, coordinates, overlaps, terrain, land/ocean, completeness)."""
        v = self.settings.get("validation", {})
        report = ValidationReport()
        ids = list(region_ids) if region_ids is not None else list(self.regions.index)
        required = v.get("required_region_fields", ["region_id", "region_type", "geometry"])
        for rid in ids:
            if rid not in self.regions.index:
                report.add("error", "unknown_region", f"Region {rid} does not exist", [rid])
                continue
            row = self.regions.loc[rid]
            geom = row.geometry
            for fld in required:
                col = {"coordinates": "centroid_lon"}.get(fld, fld)
                val = row[col] if col in row.index else None
                if fld != "geometry" and (val is None or (isinstance(val, float) and math.isnan(val))) and not geom.is_empty:
                    report.add("warning", "missing_field", f"Region {rid} is missing '{fld}'", [rid], field=fld)
            if geom is None or geom.is_empty:
                if (row["properties"] or {}).get("erased_by"):
                    report.add("warning", "region_erased", f"Region {rid} was fully covered by {row['properties']['erased_by']}", [rid])
                else:
                    report.add("error", "empty_geometry", f"Region {rid} has an empty geometry", [rid])
                continue
            if v.get("check_invalid_geometry", True) and not geom.is_valid:
                msg = explain_validity(geom)
                if self.auto_repair:
                    self.regions.at[rid, "geometry"] = clean_polygonal(geom) if row["region_type"] in POLYGON_REGION_TYPES else make_valid(geom)
                    report.repaired.append(rid)
                    report.add("warning", "geometry_repaired", f"Region {rid} was invalid and has been repaired: {msg}", [rid])
                else:
                    report.add("error", "invalid_geometry", f"Region {rid} is invalid: {msg}", [rid])
            if v.get("check_coordinate_range", True):
                xy = shapely.get_coordinates(self.regions.at[rid, "geometry"])
                if not np.isfinite(xy).all() or (np.abs(xy[:, 0]) > 180 + 1e-9).any() or (np.abs(xy[:, 1]) > 90 + 1e-9).any():
                    report.add("error", "bad_coordinates", f"Region {rid} has out-of-range coordinates", [rid])
            if row["region_type"] in POLYGON_REGION_TYPES and v.get("check_land_ocean_consistency", True):
                if float(row["area_km2"] or 0) <= 0:
                    report.add("error", "zero_area", f"Region {rid} has zero area", [rid])
            el = row["elevation_mean_m"]
            if v.get("check_land_ocean_consistency", True) and el is not None and not (isinstance(el, float) and math.isnan(el)):
                if not (-500.0 <= float(el) <= 6500.0):
                    report.add("warning", "terrain_range", f"Region {rid} mean elevation {float(el):.0f} m is implausible", [rid])
        if v.get("check_data_completeness", True):
            polys = self.polygon_regions().loc[[i for i in ids if i in self.polygon_regions().index]]
            if len(polys):
                missing_pop = int(pd.to_numeric(polys["population"], errors="coerce").isna().sum())
                missing_el = int(polys["elevation_mean_m"].isna().sum())
                if missing_pop:
                    report.add("warning", "no_population", f"{missing_pop} region(s) have no population", list(polys.index[pd.to_numeric(polys['population'], errors='coerce').isna()])[:20])
                if missing_el:
                    report.add("info", "no_terrain", f"{missing_el} region(s) have no terrain data; a global default will be used")
        if check_overlaps and v.get("check_polygon_overlap", True):
            for o in self.find_overlaps(region_ids):
                report.add("error", "overlap", f"{o['region_a']} and {o['region_b']} overlap by {o['area_km2']:.0f} km2",
                        [o["region_a"], o["region_b"]], area_km2=o["area_km2"])
        return report

    def validate_for_simulation(self) -> ValidationReport:
        """Check that the world state is a usable input for simulation.py."""
        report = ValidationReport()
        if not self.loaded:
            report.add("error", "not_loaded", "Earth data has not been loaded")
            return report
        polys = self.polygon_regions()
        if polys.empty:
            report.add("error", "no_polygons", "No polygonal regions available")
            return report
        bad = polys.index[~np.isfinite(polys["centroid_lat"].astype(float)) | ~(polys["area_km2"].astype(float) > 0)]
        if len(bad):
            report.add("error", "bad_regions", f"{len(bad)} region(s) have invalid centroid or area", list(bad)[:20])
        sub = self.validate(None, check_overlaps=True)
        for i in sub.issues:
            if i.severity == "error":
                report.issues.append(i)
        return report

    def land_ocean_report(self, region_ids: Sequence[str]) -> list[dict]:
        """Fraction of each region's area that lies over land of OTHER regions (rest = former ocean)."""
        out = []
        for rid in region_ids:
            geom = self.geometry_of(rid)
            others = [g for i, g in self.polygon_regions().geometry.items() if i != rid]
            land = shapely.union_all(others) if others else Polygon()
            inter = equal_area_km2(clean_polygonal(geom.intersection(land)), self.equal_area_crs)
            total = equal_area_km2(geom, self.equal_area_crs) or 1.0
            out.append({"region_id": rid, "fraction_over_existing_land": inter / total, "fraction_over_ocean": 1 - inter / total})
        return jsonable(out)

    # ------------------------------------------------------------------ export / import
    def _feature(self, rid: str, frame: gpd.GeoDataFrame) -> dict:
        r = frame.loc[rid]
        props = {c: jsonable(r[c]) for c in REGION_COLUMNS if c not in ("geometry", "properties")}
        props["properties"] = jsonable(r["properties"] or {})
        return {"type": "Feature", "id": rid, "properties": props, "geometry": jsonable(mapping(r.geometry)) if not r.geometry.is_empty else None}

    def to_geojson(self, region_ids: Optional[Sequence[str]] = None, region_types: Optional[Sequence[str]] = None,
                original: bool = False) -> dict:
        frame = self.original if original else self.regions
        ids = list(region_ids) if region_ids is not None else list(frame.index)
        if region_types:
            ids = [i for i in ids if frame.at[i, "region_type"] in region_types]
        return {"type": "FeatureCollection", "features": [self._feature(i, frame) for i in ids if not frame.at[i, "geometry"].is_empty]}

    def layer_to_geojson(self, name: str) -> dict:
        gdf = self.layers.get(name)
        if gdf is None:
            raise GeographicError(f"Layer '{name}' is not loaded")
        feats = [{"type": "Feature", "id": r["feature_id"],
                  "properties": jsonable({"name": r["name"], "parent_id": r["parent_id"], **(r["properties"] or {})}),
                "geometry": jsonable(mapping(r.geometry))} for _, r in gdf.iterrows() if not r.geometry.is_empty]
        return {"type": "FeatureCollection", "features": feats}

    def export_state(self) -> dict:
        """JSON-serialisable scenario state for scenarios.py (regions, moved layers, history, provenance)."""
        with self._lock:
            return {
                "schema_version": cfg(self.settings, "scenarios", "schema_version", default=1),
                "exported_at": utc_now(),
                "regions": self.to_geojson(),
                "layers": {n: self.layer_to_geojson(n) for n in self.layers if n in PARENTED_LAYERS},
                "history": copy.deepcopy(self.history),
                "accepted_overlaps": [list(k) for k in self._accepted_overlaps],
                "provenance": copy.deepcopy(self.client.provenance),
            }

    def import_state(self, state: dict) -> dict:
        """Load a state produced by export_state(). The original Earth is (re)loaded online if needed."""
        self.ensure_loaded()
        with self._lock:
            before = self._snapshot()
            try:
                rows = []
                for feat in state["regions"]["features"]:
                    p = feat["properties"]
                    rows.append({**{c: p.get(c) for c in REGION_COLUMNS if c not in ("geometry", "properties")},
                                "region_id": feat["id"], "properties": p.get("properties") or {},
                                "geometry": shape(feat["geometry"]) if feat.get("geometry") else Polygon()})
                self.regions = self._frame_from_rows(rows)
                self.layers = {}
                for name, fc in (state.get("layers") or {}).items():
                    lrows = [{"feature_id": f["id"], "name": f["properties"].get("name"), "parent_id": f["properties"].get("parent_id"),
                            "properties": {k: v for k, v in f["properties"].items() if k not in ("name", "parent_id")},
                            "geometry": shape(f["geometry"])} for f in fc["features"]]
                    self.layers[name] = gpd.GeoDataFrame(lrows, geometry="geometry", crs=WGS84)
                self.history = list(state.get("history", []))
                self._accepted_overlaps = {tuple(k) for k in state.get("accepted_overlaps", [])}  # type: ignore[misc]
                self._refresh_derived()
                self._commit(before)
                return {"regions": len(self.regions), "history": len(self.history)}
            except Exception:
                self._restore(before)
                raise

    def diff_from_original(self) -> list[dict]:
        """Per-region comparison with the original Earth (centroid shift, area change)."""
        out = []
        for rid in self.regions.index:
            if rid not in self.original.index:
                out.append({"region_id": rid, "status": "added"})
                continue
            a, b = self.original.loc[rid], self.regions.loc[rid]
            if b.geometry.is_empty and not a.geometry.is_empty:
                out.append({"region_id": rid, "status": "erased"})
                continue
            if a.geometry.is_empty or b.geometry.is_empty:
                continue
            shift = float(geodesic_distance_km(a["centroid_lon"], a["centroid_lat"], b["centroid_lon"], b["centroid_lat"]))
            a_area, b_area = float(a["area_km2"] or 0), float(b["area_km2"] or 0)
            change = (b_area - a_area) / a_area * 100 if a_area > 0 else 0.0
            ea, eb = pd.to_numeric(a["elevation_mean_m"], errors="coerce"), pd.to_numeric(b["elevation_mean_m"], errors="coerce")
            elev_changed = not (pd.isna(ea) and pd.isna(eb)) and not (pd.notna(ea) and pd.notna(eb) and abs(ea - eb) < 1e-6)
            if shift > 1.0 or abs(change) > 0.01 or elev_changed:
                out.append(jsonable({"region_id": rid, "status": "modified", "shift_km": shift, "area_change_pct": change,
                                    "elevation_before_m": a["elevation_mean_m"], "elevation_after_m": b["elevation_mean_m"]}))
        for rid in self.original.index:
            if rid not in self.regions.index:
                out.append({"region_id": rid, "status": "removed"})
        return out

    def get_history(self) -> list[dict]:
        return copy.deepcopy(self.history)


# --------------------------------------------------------------------------------------
# Module-level singleton used by FastAPI endpoints
# --------------------------------------------------------------------------------------
_ENGINE: Optional[GeographicEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> GeographicEngine:
    """Lazily create the shared GeographicEngine (loads settings.json, not the Earth data)."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = GeographicEngine()
        return _ENGINE