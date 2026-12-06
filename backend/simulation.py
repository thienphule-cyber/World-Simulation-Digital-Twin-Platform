"""
simulation.py - Natural-environment simulation: climate & atmosphere, ocean, hydrology, geology, ecosystem.

Design
------
* Every simulator is a SimulationModule with declared inputs (`depends_on`) and feedback inputs
(`feedback_from`). The SimulationEngine orders modules topologically and iterates feedback loops
until the change between iterations is below a tolerance (dependency-based coupled simulation).
* society.py can plug in more modules (population, infrastructure, economy, geopolitics) through
`register_module`; they see all natural-environment results in `ctx.results`.
* The same models are evaluated twice - on the ORIGINAL Earth and on the MODIFIED world - so systematic
model bias cancels in the comparison. Results are reported as baseline-vs-scenario deltas.
* Three modes: instant_analysis (fast analytic estimates), scientific_simulation (adds a numerical
1-D energy-balance climate model and Monte-Carlo uncertainty) and ai_prediction (scientific run
followed by an optional hook into analysis.py).
* Heavy runs are executed in background jobs (JobManager), never inside an HTTP request.

Honesty note
------------
These are idealised, parameterised models (zonal climatology, Budyko water balance, Miami NPP model,
Whittaker-style biomes...). They are NOT a general circulation model. Every result carries metadata:
kind, assumptions, resolution, uncertainty method and a confidence level.
"""
from __future__ import annotations

import copy
import logging
import math
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import shapely
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree

try:  # works both as `backend.simulation` and as a top-level module
    from .geographic import (CoastIndex, GeographicEngine, ValidationReport, cfg, destination_point,
                            effective_elevation_m, geodesic_length_km, jsonable, lonlat_to_xyz, utc_now,
                            EARTH_RADIUS_KM, POLYGON_REGION_TYPES)
except ImportError:  # pragma: no cover
    from geographic import (CoastIndex, GeographicEngine, ValidationReport, cfg, destination_point,
                            effective_elevation_m, geodesic_length_km, jsonable, lonlat_to_xyz, utc_now,
                            EARTH_RADIUS_KM, POLYGON_REGION_TYPES)

logger = logging.getLogger("world_simulator.simulation")

MODES = ("instant_analysis", "scientific_simulation", "ai_prediction")


# --------------------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------------------
class SimulationError(Exception):
    pass


class SimulationInputError(SimulationError):
    def __init__(self, message: str, report: Optional[ValidationReport] = None):
        super().__init__(message)
        self.report = report


class SimulationTimeout(SimulationError):
    pass


class SimulationCancelled(SimulationError):
    pass


# --------------------------------------------------------------------------------------
# Result containers
# --------------------------------------------------------------------------------------
@dataclass
class ResultMeta:
    """Provenance of a module result: lets users tell observation, computation and prediction apart."""
    module: str
    kind: str = "computed"                 # observed | computed | predicted
    mode: str = "instant_analysis"
    data_sources: list[str] = field(default_factory=list)
    data_time: Optional[str] = None
    assumptions: list[str] = field(default_factory=list)
    resolution: str = ""
    uncertainty_method: str = "none"       # none | monte_carlo
    confidence: str = "medium"             # low | medium | high
    horizon_years: float = 0.0
    warnings: list[str] = field(default_factory=list)
    runtime_s: float = 0.0


@dataclass
class ModuleOutput:
    regions: dict[str, dict]
    globals: dict = field(default_factory=dict)
    meta: Optional[ResultMeta] = None


@dataclass
class SimulationResult:
    run_id: str
    created_at: str
    mode: str
    horizon_years: float
    modules: list[str]
    scenario: dict[str, dict[str, dict]]          # module -> region -> metrics (at horizon_years)
    baseline: dict[str, dict[str, dict]]          # module -> region -> metrics (original Earth)
    delta: dict[str, dict[str, dict]]             # module -> region -> scenario - baseline
    equilibrium: dict[str, dict[str, dict]]       # module -> region -> metrics at full equilibrium
    module_globals: dict[str, dict]
    meta: dict[str, dict]
    summary: dict
    convergence: dict
    warnings: list[str]
    provenance: dict
    world_version: int
    runtime_s: float

    def to_dict(self, include_baseline: bool = False, include_equilibrium: bool = False,
                decimals: int = 4) -> dict:
        d = asdict(self)
        if not include_baseline:
            d.pop("baseline")
        if not include_equilibrium:
            d.pop("equilibrium")
        return _round(jsonable(d), decimals)


def _round(obj: Any, nd: int) -> Any:
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


# --------------------------------------------------------------------------------------
# Physical reference tables (idealised zonal climatology) and small helpers
# --------------------------------------------------------------------------------------
_LAT = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], float)
_T_SEA_LEVEL = np.array([27.0, 26.8, 25.0, 20.5, 14.5, 8.0, 1.0, -7.0, -15.0, -20.0])      # deg C (zonal mean at ~300 m)
_P_ZONAL = np.array([2000, 1500, 750, 450, 750, 800, 600, 300, 200, 150], float)             # mm/yr
_SST = np.array([27.5, 27.3, 25.5, 21.5, 15.0, 8.0, 2.0, -1.0, -1.8, -1.8])                  # deg C
_SLP_LAT = np.array([0, 15, 30, 45, 60, 75, 90], float)
_SLP = np.array([1010, 1013, 1018, 1014, 1003, 1008, 1013], float)                           # hPa
_U_LAT = np.array([0, 10, 15, 25, 30, 40, 50, 60, 70, 90], float)
_U = np.array([-1.0, -4.0, -5.0, -2.0, 0.0, 6.0, 8.0, 5.0, -1.0, -3.0])                      # m/s, + = westerly
_V_LAT = np.array([0, 15, 30, 45, 60, 75, 90], float)
_V = np.array([0.0, -2.5, -0.5, 2.0, 0.5, -1.5, -1.0])                                       # m/s, + = poleward
_MONTHS = np.arange(12) + 0.5
_SEASON = np.cos(2 * np.pi * (_MONTHS - 6.5) / 12.0)                                         # +1 in July (NH summer)
S0 = 1361.0                                                                                  # W/m2
REFERENCE_ELEVATION_M = 300.0   # mean land elevation implicit in the zonal temperature anchors


def stable_seed(text: str, base: int = 0) -> int:
    return (zlib.crc32(text.encode("utf-8")) + base) & 0xFFFFFFFF


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def soil_quality(t_ann: np.ndarray, p_ann: np.ndarray) -> np.ndarray:
    """Soil fertility proxy: best in temperate, moderately humid climates; poor when frozen, dry or leached."""
    return np.clip(np.exp(-((t_ann - 12.0) / 15.0) ** 2) * np.exp(-(np.log(np.maximum(p_ann, 20) / 900.0) / 1.2) ** 2), 0.03, 1.0)


KOPPEN_NAMES = {
    "Af": "Tropical rainforest", "Am": "Tropical monsoon", "Aw": "Tropical savanna",
    "BWh": "Hot desert", "BWk": "Cold desert", "BSh": "Hot semi-arid", "BSk": "Cold semi-arid",
    "Csa": "Hot-summer Mediterranean", "Csb": "Warm-summer Mediterranean", "Csc": "Cold-summer Mediterranean",
    "Cwa": "Monsoon humid subtropical", "Cwb": "Subtropical highland", "Cwc": "Cold subtropical highland",
    "Cfa": "Humid subtropical", "Cfb": "Temperate oceanic", "Cfc": "Subpolar oceanic",
    "Dsa": "Hot-summer continental (dry summer)", "Dsb": "Warm-summer continental (dry summer)",
    "Dsc": "Subarctic (dry summer)", "Dsd": "Extremely cold subarctic (dry summer)",
    "Dwa": "Monsoon hot-summer continental", "Dwb": "Monsoon warm-summer continental",
    "Dwc": "Monsoon subarctic", "Dwd": "Extremely cold monsoon subarctic",
    "Dfa": "Hot-summer humid continental", "Dfb": "Warm-summer humid continental",
    "Dfc": "Subarctic", "Dfd": "Extremely cold subarctic", "ET": "Tundra", "EF": "Ice cap",
}


def koppen_classify(t_month: np.ndarray, p_month: np.ndarray, lat: float) -> str:
    """Koeppen-Geiger class from 12 monthly temperatures (deg C) and precipitation (mm)."""
    t, p = np.asarray(t_month, float), np.asarray(p_month, float)
    t_ann, p_ann, t_max, t_min = t.mean(), p.sum(), t.max(), t.min()
    summer = [3, 4, 5, 6, 7, 8] if lat >= 0 else [9, 10, 11, 0, 1, 2]
    winter = [m for m in range(12) if m not in summer]
    p_sum, p_win = p[summer], p[winter]
    if t_max < 10:
        return "EF" if t_max < 0 else "ET"
    if p_win.sum() >= 0.7 * p_ann:
        p_th = 2 * t_ann
    elif p_sum.sum() >= 0.7 * p_ann:
        p_th = 2 * t_ann + 28
    else:
        p_th = 2 * t_ann + 14
    if p_ann < 10 * p_th:
        return ("BW" if p_ann < 5 * p_th else "BS") + ("h" if t_ann >= 18 else "k")
    if t_min >= 18:
        if p.min() >= 60:
            return "Af"
        return "Am" if p.min() >= 100 - p_ann / 25 else "Aw"
    group = "C" if t_min > -3 else "D"
    if p_sum.min() < 40 and p_sum.min() < p_win.max() / 3:
        second = "s"
    elif p_win.min() < p_sum.max() / 10:
        second = "w"
    else:
        second = "f"
    warm_months = int((t >= 10).sum())
    if t_max >= 22:
        third = "a"
    elif warm_months >= 4:
        third = "b"
    elif group == "D" and t_min < -38:
        third = "d"
    else:
        third = "c"
    return group + second + third


def koppen_name(code: str) -> str:
    return KOPPEN_NAMES.get(code, code)


# --------------------------------------------------------------------------------------
# Climate parameters (perturbed for Monte-Carlo uncertainty)
# --------------------------------------------------------------------------------------
@dataclass
class ClimateParams:
    """Perturbable model parameters, each of shape (S, 1) where S is the number of Monte-Carlo samples."""
    lapse_rate: np.ndarray       # deg C per km
    temp_bias: np.ndarray        # deg C added to the zonal sea-level temperature
    precip_scale: np.ndarray     # multiplicative factor on precipitation
    coast_scale: np.ndarray      # multiplicative error on distance-to-coast (continentality)

    @property
    def n(self) -> int:
        return self.lapse_rate.shape[0]

    @classmethod
    def nominal(cls) -> "ClimateParams":
        one = lambda v: np.full((1, 1), v, float)
        return cls(one(6.5), one(0.0), one(1.0), one(1.0))

    @classmethod
    def sample(cls, n: int, seed: int) -> "ClimateParams":
        rng = np.random.default_rng(seed)
        col = lambda a: np.asarray(a, float).reshape(-1, 1)
        return cls(col(np.clip(rng.normal(6.5, 0.7, n), 4.5, 8.5)), col(rng.normal(0.0, 1.0, n)),
                col(rng.lognormal(0.0, 0.18, n)), col(rng.lognormal(0.0, 0.15, n)))


def compute_climate_points(lat, elev_m, coast_km, ocean_w, ocean_e, coastal_anom_c, global_dt, params: ClimateParams) -> dict:
    """
    Idealised climatology at P points for S parameter draws. Inputs are (P,) arrays, outputs are
    (S,P) or (S,P,12). Pure NumPy broadcasting, so a Monte-Carlo run is a single vectorised call.
    """
    lat = np.asarray(lat, float)[None, :]
    alat = np.abs(lat)
    hemi = np.where(lat >= 0, 1.0, -1.0)
    elev = np.asarray(elev_m, float)[None, :]
    elev_km = np.maximum(elev - REFERENCE_ELEVATION_M, -REFERENCE_ELEVATION_M) / 1000.0   # relative to the anchors' ~300 m
    coast = np.asarray(coast_km, float)[None, :] * params.coast_scale
    ow, oe = np.asarray(ocean_w, bool)[None, :], np.asarray(ocean_e, bool)[None, :]
    k = 1.0 - np.exp(-coast / 1500.0)                                   # continentality 0 (maritime) .. 1

    # --- temperature
    t_sl = np.interp(alat, _LAT, _T_SEA_LEVEL) + params.temp_bias
    t_ann = t_sl - params.lapse_rate * elev_km + np.asarray(coastal_anom_c, float)[None, :] + np.asarray(global_dt, float)[None, :]
    amp = (1.5 + 0.10 * alat) * (1.0 + 2.0 * k)                         # half annual range
    t_m = t_ann[..., None] + (hemi * amp)[..., None] * _SEASON          # (S,P,12)

    # --- precipitation
    cont = 0.35 + 0.65 * np.exp(-coast / 1500.0)
    oro = 1.0 + 0.0003 * np.clip(np.minimum(elev, 2500.0) - REFERENCE_ELEVATION_M, -300.0, None) - 0.00025 * np.maximum(elev - 3000.0, 0.0)
    landness = 1.0 - np.exp(-coast / 250.0)
    dry_belt = np.exp(-((alat - 26.0) / 7.0) ** 2) * (1.0 - 0.6 * (ow & oe))      # subtropical-high subsidence over land
    p_ann = np.maximum(np.interp(alat, _LAT, _P_ZONAL) * cont * oro * (1.0 - 0.95 * dry_belt * landness) * params.precip_scale, 10.0)
    s_trop = 0.6 * np.exp(-((alat - 12.0) / 10.0) ** 2)
    s_east = 0.4 * np.exp(-((alat - 28.0) / 9.0) ** 2) * (oe & ~ow)
    s_cont = 0.35 * k * np.exp(-((alat - 47.0) / 14.0) ** 2)
    s_med = -0.75 * np.exp(-((alat - 36.0) / 7.0) ** 2) * (ow & ~oe) * (1.0 - k)
    s = np.clip(s_trop + s_east + s_cont + s_med, -0.9, 0.9)
    p_m = p_ann[..., None] / 12.0 * (1.0 + (hemi * s)[..., None] * _SEASON)

    # --- water demand and humidity
    bio_t = np.clip(t_m, 0.0, 30.0).mean(axis=-1)                       # Holdridge biotemperature
    pet = np.maximum(58.93 * bio_t, 25.0)
    ai = p_ann / pet                                                     # aridity index (UNEP)
    rh = np.clip(30.0 + 55.0 * ai / (ai + 0.6) + 10.0 * (1.0 - k), 10.0, 98.0)
    cloud = np.clip(0.25 + 0.6 * ai / (ai + 1.0), 0.25, 0.85)

    # --- atmosphere
    slp = np.interp(alat, _SLP_LAT, _SLP)
    pressure = slp * np.power(1.0 - 2.25577e-5 * np.clip(elev, 0, None), 5.25588)
    gain = 1.0 + 0.15 * (1.0 - k)
    u = np.interp(alat, _U_LAT, _U) * np.where((hemi < 0) & (np.interp(alat, _U_LAT, _U) > 0), 1.25, 1.0) * gain
    v = hemi * np.interp(alat, _V_LAT, _V) * gain
    speed = np.hypot(u, v)
    wind_dir = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0           # meteorological: direction wind comes FROM
    x = np.sin(np.radians(lat))
    toa = S0 / 4.0 * (1.0 - 0.482 * (3 * x ** 2 - 1) / 2.0)             # annual-mean top-of-atmosphere insolation
    solar = toa * (0.78 - 0.4 * cloud)

    # --- extremes (0..1 indices)
    t_hot, t_cold = t_m.max(axis=-1) + 0.3 * amp, t_m.min(axis=-1) - 0.3 * amp
    sst = np.interp(alat, _LAT, _SST)
    cyc = (np.exp(-((alat - 17.0) / 9.0) ** 2) * _clip01((sst - 25.5) / 3.0) * np.exp(-coast / 600.0))
    extremes = {
        "heat_extreme_index": _clip01((t_hot - 30.0) / 15.0),
        "cold_extreme_index": _clip01((-t_cold - 10.0) / 40.0),
        "drought_risk_index": _clip01((0.65 - ai) / 0.65),
        "flood_risk_index": _clip01(p_m.max(axis=-1) / 300.0) * (1.2 - 0.5 * _clip01(elev / 2000.0)),
        "tropical_cyclone_index": cyc,
        "windstorm_index": _clip01((speed - 5.0) / 6.0) * (alat > 35),
    }
    extremes["flood_risk_index"] = _clip01(extremes["flood_risk_index"])
    return {"t_ann": t_ann, "t_m": t_m, "p_ann": p_ann, "p_m": p_m, "pet": pet, "ai": ai, "rh": rh, "cloud": cloud,
            "pressure": pressure, "u": u, "v": v, "speed": speed, "wind_dir": wind_dir, "toa": toa, "solar": solar,
            "k": k, "amp": amp, "coast": coast, **extremes}


# --------------------------------------------------------------------------------------
# Numerical energy-balance climate model (scientific mode)
# --------------------------------------------------------------------------------------
class EnergyBalanceModel:
    """
    Budyko-Sellers / North (1975) 1-D zonal energy-balance model on equal-area latitude bands:
        0 = Q S(x) (1 - alpha(T)) - (A + B T) + d/dx[ D (1 - x^2) dT/dx ],  x = sin(latitude)
    with ice-albedo feedback and land fraction affecting albedo and meridional heat transport.
    """

    def __init__(self, n_bands: int = 90, A: float = 203.3, B: float = 2.09, D: float = 0.649,
                albedo_ocean: float = 0.30, albedo_land: float = 0.34, albedo_ice: float = 0.62):
        self.n, self.A, self.B, self.D = n_bands, A, B, D
        self.a_ocean, self.a_land, self.a_ice = albedo_ocean, albedo_land, albedo_ice
        self.dx = 2.0 / n_bands
        self.x = -1.0 + self.dx * (np.arange(n_bands) + 0.5)
        self.x_edge = -1.0 + self.dx * np.arange(n_bands + 1)
        self.lat_deg = np.degrees(np.arcsin(self.x))
        self.insolation = S0 / 4.0 * (1.0 - 0.482 * (3 * self.x ** 2 - 1) / 2.0)

    def _albedo(self, t: np.ndarray, f_land: np.ndarray) -> np.ndarray:
        a0 = f_land * self.a_land + (1.0 - f_land) * self.a_ocean
        ice = 0.5 * (1.0 - np.tanh((t + 10.0) / 2.0))
        return a0 + (self.a_ice - a0) * ice

    def solve(self, land_fraction: np.ndarray, iterations: int = 300, tol: float = 1e-6) -> np.ndarray:
        """Steady-state zonal temperature (deg C) for a land fraction per band (south -> north)."""
        f = np.asarray(land_fraction, float)
        f_edge = np.concatenate([[f[0]], 0.5 * (f[1:] + f[:-1]), [f[-1]]])
        de = self.D * (1.0 - 0.25 * f_edge) * (1.0 - self.x_edge ** 2) / self.dx ** 2   # zero at the poles
        diag = -(de[:-1] + de[1:]) - self.B
        ab = np.zeros((3, self.n))
        ab[0, 1:] = de[1:-1]
        ab[1, :] = diag
        ab[2, :-1] = de[1:-1]
        t = np.full(self.n, 15.0)
        for _ in range(iterations):
            forcing = self.insolation * (1.0 - self._albedo(t, f)) - self.A
            t_new = solve_banded((1, 1), ab, -forcing)
            if np.max(np.abs(t_new - t)) < tol:
                t = t_new
                break
            t = 0.5 * t + 0.5 * t_new                                  # damped fixed-point iteration
        return t

    def summary(self, t: np.ndarray) -> dict:
        ice_edge = None
        cold = np.where((t < -10.0) & (self.lat_deg > 0))[0]
        if len(cold):
            ice_edge = float(self.lat_deg[cold[0] - 1] if cold[0] > 0 else self.lat_deg[0])
        return {"global_mean_c": float(t.mean()), "north_pole_c": float(t[-1]), "south_pole_c": float(t[0]),
                "equator_c": float(t[self.n // 2]), "northern_ice_edge_lat": ice_edge}


# --------------------------------------------------------------------------------------
# World view: what the modules see (regions, sampled points, coast, layers)
# --------------------------------------------------------------------------------------
@dataclass
class RegionSample:
    region_id: str
    lon: np.ndarray
    lat: np.ndarray
    w: np.ndarray            # normalised area weights (sum = 1)
    elev: np.ndarray
    coast_km: np.ndarray
    ocean_w: np.ndarray      # ocean within reach to the west
    ocean_e: np.ndarray      # ocean within reach to the east
    area_km2: float
    population: float
    centroid_lon: float
    centroid_lat: float
    elev_mean: float
    elev_std: float
    properties: dict


class WorldView:
    """Read-only snapshot of one world (original or modified) prepared for the simulation modules."""

    def __init__(self, label: str, regions, coast: CoastIndex, layers: dict, resolution_deg: float,
                max_points: int, seed: int, baseline_area: Optional[dict[str, float]] = None):
        self.label, self.regions, self.coast, self.layers = label, regions, coast, layers
        self.resolution_deg, self.max_points, self.seed = resolution_deg, max_points, seed
        polys = regions[regions["region_type"].isin(POLYGON_REGION_TYPES)]
        self._ids = [i for i in polys.index if not polys.at[i, "geometry"].is_empty]
        self._samples: dict[str, RegionSample] = {}
        self._tree_cache: dict[str, Optional[cKDTree]] = {}
        self._layer_cache: dict[tuple, float] = {}
        self.baseline_area = baseline_area or {}

    def region_ids(self) -> list[str]:
        return list(self._ids)

    def _grid(self, geom, rid: str) -> tuple[np.ndarray, np.ndarray]:
        minx, miny, maxx, maxy = geom.bounds
        for res in (self.resolution_deg, self.resolution_deg / 2, self.resolution_deg / 4, self.resolution_deg / 8):
            xs = np.arange(np.floor(minx / res) * res + res / 2, maxx, res)
            ys = np.arange(np.floor(miny / res) * res + res / 2, maxy, res)
            if xs.size * ys.size > 400000:  # guard against absurd grids
                res *= 4
                xs = np.arange(np.floor(minx / res) * res + res / 2, maxx, res)
                ys = np.arange(np.floor(miny / res) * res + res / 2, maxy, res)
            gx, gy = np.meshgrid(xs, ys)
            mask = shapely.contains_xy(geom, gx.ravel(), gy.ravel())
            if mask.sum() >= 6:
                lon, lat = gx.ravel()[mask], gy.ravel()[mask]
                break
        else:
            rp = geom.representative_point()
            lon, lat = np.array([rp.x]), np.array([rp.y])
        if lon.size > self.max_points:
            idx = np.sort(np.random.default_rng(stable_seed(rid, self.seed)).choice(lon.size, self.max_points, replace=False))
            lon, lat = lon[idx], lat[idx]
        return lon, lat

    def sample(self, rid: str) -> RegionSample:
        if rid in self._samples:
            return self._samples[rid]
        row = self.regions.loc[rid]
        lon, lat = self._grid(row.geometry, rid)
        w = np.cos(np.radians(lat))
        w = w / w.sum() if w.sum() > 0 else np.full(lat.shape, 1.0 / lat.size)
        elev_mean = effective_elevation_m(row)
        std = row["elevation_std_m"]
        std = 0.0 if std is None or (isinstance(std, float) and math.isnan(std)) else float(std)
        lon_w, lat_w = destination_point(lon, lat, 270.0, 600.0)
        lon_w2, lat_w2 = destination_point(lon, lat, 270.0, 1500.0)
        lon_e, lat_e = destination_point(lon, lat, 90.0, 600.0)
        lon_e2, lat_e2 = destination_point(lon, lat, 90.0, 1500.0)
        ocean_w = ~self.coast.is_land(lon_w, lat_w) & ~self.coast.is_land(lon_w2, lat_w2)
        ocean_e = ~self.coast.is_land(lon_e, lat_e) & ~self.coast.is_land(lon_e2, lat_e2)
        pop = float(np.nan_to_num(float(row["population"]) if row["population"] is not None else 0.0))
        s = RegionSample(rid, lon, lat, w, np.full(lon.shape, elev_mean), self.coast.distance_to_coast_km(lon, lat),
                        ocean_w, ocean_e, float(row["area_km2"] or 0.0), pop, float(row["centroid_lon"]),
                        float(row["centroid_lat"]), elev_mean, std, dict(row["properties"] or {}))
        self._samples[rid] = s
        return s

    def kdtree(self, layer: str) -> Optional[cKDTree]:
        """KD-tree (unit-sphere coordinates) over the vertices of a line/point layer, or None if not loaded."""
        if layer in self._tree_cache:
            return self._tree_cache[layer]
        gdf = self.layers.get(layer)
        tree = None
        if gdf is not None and len(gdf):
            geoms = [shapely.segmentize(g, 0.5) if g.geom_type not in ("Point", "MultiPoint") else g for g in gdf.geometry]
            xy = shapely.get_coordinates(shapely.GeometryCollection(geoms))
            if len(xy):
                tree = cKDTree(lonlat_to_xyz(xy[:, 0], xy[:, 1]))
        self._tree_cache[layer] = tree
        return tree

    def layer_total(self, layer: str, rid: str) -> float:
        """Total river length (km) or lake area (km2) of a parented layer for one region."""
        key = (layer, rid)
        if key not in self._layer_cache:
            gdf = self.layers.get(layer)
            total = 0.0
            if gdf is not None and "parent_id" in gdf.columns:
                for g in gdf.geometry[gdf["parent_id"] == rid]:
                    total += geodesic_length_km(g)
            self._layer_cache[key] = total
        return self._layer_cache[key]

    def land_fraction(self, n_bands: int, res_deg: float = 1.0) -> np.ndarray:
        key = ("landfrac", n_bands, res_deg)
        if key not in self._layer_cache:
            self._layer_cache[key] = self.coast.land_fraction_by_band(n_bands, res_deg)  # type: ignore[assignment]
        return self._layer_cache[key]  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Module framework
# --------------------------------------------------------------------------------------
@dataclass
class SimulationContext:
    world: WorldView
    settings: dict
    mode: str
    climate_params: ClimateParams
    horizon_years: float = 0.0
    iteration: int = 0
    results: dict[str, ModuleOutput] = field(default_factory=dict)       # modules finished in this iteration
    previous: dict[str, ModuleOutput] = field(default_factory=dict)      # previous iteration (feedback inputs)
    baseline: Optional[dict[str, ModuleOutput]] = None                   # original-Earth results (scenario runs only)
    extras: dict = field(default_factory=dict)
    check: Callable[[], None] = lambda: None                             # raises on timeout / cancellation

    def dep(self, name: str) -> Optional[ModuleOutput]:
        return self.results.get(name) or self.previous.get(name)

    def base_region(self, module: str, rid: str) -> Optional[dict]:
        return self.baseline[module].regions.get(rid) if self.baseline and module in self.baseline else None


class SimulationModule:
    """Base class. Subclasses implement run(ctx) and are registered with @register_module."""
    name: str = "module"
    depends_on: tuple[str, ...] = ()
    feedback_from: tuple[str, ...] = ()
    tau_years: float = 10.0          # e-folding time of the response to a change (used for the time axis)
    state_scale: float = 1.0         # scale for the convergence test
    sources: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    resolution_note: str = ""

    def run(self, ctx: SimulationContext) -> ModuleOutput:  # pragma: no cover - interface
        raise NotImplementedError

    def state_vector(self, out: ModuleOutput) -> Optional[np.ndarray]:
        return None

    def make_meta(self, ctx: SimulationContext, warnings: Sequence[str] = (), runtime: float = 0.0) -> ResultMeta:
        return ResultMeta(
            module=self.name, kind="computed", mode=ctx.mode, data_sources=list(self.sources),
            assumptions=list(self.assumptions), resolution=self.resolution_note or f"{ctx.world.resolution_deg:g} deg sampling grid",
            uncertainty_method="monte_carlo" if ctx.climate_params.n > 1 else "none",
            horizon_years=ctx.horizon_years, warnings=list(warnings), runtime_s=runtime)


class ModuleRegistry:
    def __init__(self) -> None:
        self._modules: dict[str, SimulationModule] = {}

    def register(self, module: SimulationModule) -> SimulationModule:
        self._modules[module.name] = module
        return module

    def get(self, name: str) -> Optional[SimulationModule]:
        return self._modules.get(name)

    def names(self) -> list[str]:
        return list(self._modules)


default_registry = ModuleRegistry()


def register_module(cls):
    """Class decorator: instantiate and register a SimulationModule subclass (also used by society.py)."""
    default_registry.register(cls())
    return cls


def _wmean(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean over the point axis: (S,P) -> (S,), (S,P,12) -> (S,12)."""
    return (a * w[None, :]).sum(axis=1) if a.ndim == 2 else (a * w[None, :, None]).sum(axis=1)


def _stat(x: np.ndarray) -> tuple[float, Optional[list[float]]]:
    x = np.asarray(x, float).ravel()
    if x.size > 1:
        return float(np.median(x)), [float(np.percentile(x, 5)), float(np.percentile(x, 95))]
    return float(x[0]), None


# --------------------------------------------------------------------------------------
# Climate & atmosphere
# --------------------------------------------------------------------------------------
@register_module
class ClimateModule(SimulationModule):
    name = "climate"
    depends_on = ("geographic",)
    feedback_from = ("ocean",)
    tau_years = 5.0
    state_scale = 1.0
    sources = ("Natural Earth geometry", "Idealised zonal climatology (empirical anchors)", "Koeppen-Geiger rules")
    assumptions = (
        "Temperature/precipitation follow an idealised zonal climatology modified by elevation, continentality and coastal currents.",
        "Terrain is represented by each region's mean elevation (no sub-regional relief).",
        "Land-sea contrast is judged by distance to the nearest coast and 600/1500 km ocean probes east and west.",
        "Not a general circulation model: no explicit monsoon, ENSO, jet-stream or rain-shadow dynamics.",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0, params = time.time(), ctx.climate_params
        prev_ocean = ctx.previous.get("ocean")
        zonal = ctx.extras.get("zonal_anomaly")
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs = ctx.world.sample(rid)
            anom = 0.0
            if prev_ocean and rid in prev_ocean.regions:
                anom = float(prev_ocean.regions[rid].get("coastal_temperature_anomaly_c") or 0.0)
            gdt = np.interp(rs.lat, zonal[0], zonal[1]) if zonal else np.zeros_like(rs.lat)
            f = compute_climate_points(rs.lat, rs.elev, rs.coast_km, rs.ocean_w, rs.ocean_e,
                                    np.full(rs.lat.shape, anom), gdt, params)
            agg = {k: _wmean(v, rs.w) for k, v in f.items() if v.ndim >= 2 and k not in ("t_m", "p_m")}
            t_m = np.median(_wmean(f["t_m"], rs.w), axis=0)
            p_m = np.median(_wmean(f["p_m"], rs.w), axis=0)
            code = koppen_classify(t_m, p_m, rs.centroid_lat)
            temp, temp_ci = _stat(agg["t_ann"])
            prec, prec_ci = _stat(agg["p_ann"])
            ai, ai_ci = _stat(agg["ai"])
            val = {k: _stat(v)[0] for k, v in agg.items()}
            rec = {
                "temperature_c": temp, "temperature_warmest_month_c": float(t_m.max()), "temperature_coldest_month_c": float(t_m.min()),
                "temperature_range_c": float(t_m.max() - t_m.min()),
                "monthly_temperature_c": [float(v) for v in t_m],
                "precipitation_mm": prec, "monthly_precipitation_mm": [float(v) for v in p_m],
                "potential_evapotranspiration_mm": val["pet"], "aridity_index": ai,
                "humidity_pct": val["rh"], "cloud_fraction": val["cloud"],
                "pressure_hpa": val["pressure"], "wind_u_ms": val["u"], "wind_v_ms": val["v"], "wind_speed_ms": val["speed"],
                "wind_from_deg": float(np.degrees(np.arctan2(-val["u"], -val["v"])) % 360.0),
                "toa_insolation_wm2": float(f["toa"][0, 0]) if f["toa"].shape[1] else 0.0,
                "solar_radiation_wm2": val["solar"], "continentality": val["k"],
                "distance_to_coast_km": float((rs.coast_km * rs.w).sum()),
                "koppen": code, "climate_zone": koppen_name(code),
                "heat_extreme_index": val["heat_extreme_index"], "cold_extreme_index": val["cold_extreme_index"],
                "drought_risk_index": val["drought_risk_index"], "flood_risk_index": val["flood_risk_index"],
                "tropical_cyclone_index": val["tropical_cyclone_index"], "windstorm_index": val["windstorm_index"],
                "elevation_m": rs.elev_mean, "centroid_lat": rs.centroid_lat, "sample_points": int(rs.lat.size),
            }
            ci = {}
            if temp_ci:
                ci["temperature_c"], ci["precipitation_mm"], ci["aridity_index"] = temp_ci, prec_ci, ai_ci
            if ci:
                rec["uncertainty"] = ci
            out[rid] = rec
        area = np.array([ctx.world.sample(r).area_km2 for r in out])
        wa = area / area.sum() if area.sum() > 0 else area
        glob = {"land_mean_temperature_c": float(np.dot(wa, [out[r]["temperature_c"] for r in out])),
                "land_mean_precipitation_mm": float(np.dot(wa, [out[r]["precipitation_mm"] for r in out]))}
        return ModuleOutput(out, glob, self.make_meta(ctx, runtime=time.time() - t0))

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["temperature_c"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Ocean
# --------------------------------------------------------------------------------------
@register_module
class OceanModule(SimulationModule):
    name = "ocean"
    depends_on = ("geographic", "climate")
    tau_years = 30.0
    state_scale = 1.0
    sources = ("Natural Earth geometry", "Idealised zonal sea-surface temperature")
    assumptions = (
        "Ocean currents are parameterised by the coast's orientation (ocean to the east/west) and latitude band, not solved.",
        "Warm western-boundary currents, North-Atlantic-Drift-type warming of high-latitude west coasts and cold eastern-boundary currents are the only modelled current effects.",
        "Coastline length is estimated from the share of boundary points that lie on the coast.",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim = ctx.results.get("climate") or ctx.previous.get("climate")
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs = ctx.world.sample(rid)
            alat = np.abs(rs.lat)
            hemi_scale = np.where(rs.lat >= 0, 1.0, 0.5)
            bell = lambda c, wd: np.exp(-((alat - c) / wd) ** 2)
            warm_wb = 1.5 * bell(28.0, 9.0) * (rs.ocean_e & ~rs.ocean_w)
            warm_drift = 5.0 * bell(55.0, 12.0) * (rs.ocean_w & ~rs.ocean_e) * hemi_scale
            cold_eb = -2.0 * bell(23.0, 10.0) * (rs.ocean_w & ~rs.ocean_e)
            reach = np.exp(-rs.coast_km / 250.0)                     # the effect fades inland
            anom = float(((warm_wb + warm_drift + cold_eb) * reach * rs.w).sum())
            regime = "none"
            if abs(anom) > 0.15:
                regime = ("warm_western_boundary" if (warm_wb * rs.w).sum() >= max((warm_drift * rs.w).sum(), -(cold_eb * rs.w).sum())
                          else "north_atlantic_drift_type" if (warm_drift * rs.w).sum() >= -(cold_eb * rs.w).sum()
                        else "cold_eastern_boundary")
            upwelling = float(np.clip(-(cold_eb * reach * rs.w).sum() / 2.0, 0, 1))
            coastal_fraction = float((rs.w * (rs.coast_km < 250.0)).sum())
            geom = ctx.world.regions.at[rid, "geometry"]
            bpts = shapely.get_coordinates(shapely.segmentize(geom.boundary, 0.25))
            on_coast = ctx.world.coast.distance_to_coast_km(bpts[:, 0], bpts[:, 1]) < 40.0 if len(bpts) else np.array([False])
            perimeter = geodesic_length_km(geom.boundary)
            coastline = float(perimeter * on_coast.mean()) if len(bpts) else 0.0
            sst = float(np.interp(abs(rs.centroid_lat), _LAT, _SST))
            elev = rs.elev_mean
            out[rid] = {
                "coastal_temperature_anomaly_c": anom, "current_regime": regime, "upwelling_index": upwelling,
                "sea_surface_temperature_c": sst + anom, "coastal_fraction": coastal_fraction,
                "coastline_km": coastline, "mean_distance_to_coast_km": float((rs.coast_km * rs.w).sum()),
                "is_landlocked": bool(coastline < 1.0), "ocean_moderation": float(1.0 - (clim.regions[rid]["continentality"] if clim and rid in clim.regions else 0.5)),
                "sea_level_rise_exposure_index": float(coastal_fraction * np.clip((15.0 - elev) / 15.0, 0, 1)),
                "tropical_cyclone_index": clim.regions[rid]["tropical_cyclone_index"] if clim and rid in clim.regions else 0.0,
            }
        land_frac = float(ctx.world.land_fraction(36, 2.0).mean())
        glob = {"land_fraction": land_frac, "ocean_fraction": 1.0 - land_frac}
        return ModuleOutput(out, glob, self.make_meta(ctx, runtime=time.time() - t0))

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["coastal_temperature_anomaly_c"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Hydrology
# --------------------------------------------------------------------------------------
@register_module
class HydrologyModule(SimulationModule):
    name = "hydrology"
    depends_on = ("geographic", "climate")
    tau_years = 5.0
    state_scale = 25.0
    sources = ("Natural Earth rivers & lakes (if loaded)", "Budyko (1974) water-balance curve")
    assumptions = (
        "Annual water balance: evapotranspiration follows the Budyko curve; runoff = precipitation - evapotranspiration.",
        "Groundwater recharge is 10-30 % of runoff depending on aridity.",
        "Rivers and lakes loaded from Natural Earth move with their country; routing between basins is not modelled.",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim = ctx.results["climate"]
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs, c = ctx.world.sample(rid), clim.regions[rid]
            p, pet = c["precipitation_mm"], max(c["potential_evapotranspiration_mm"], 1.0)
            phi = pet / max(p, 1.0)
            et_ratio = math.sqrt(max(phi * math.tanh(1.0 / phi) * (1.0 - math.exp(-phi)), 0.0))
            et = p * min(et_ratio, 1.0)
            runoff = max(p - et, 0.0)
            snow_share = float(np.sum(np.array(c["monthly_precipitation_mm"]) * (np.array(c["monthly_temperature_c"]) < 0.0)) / max(p, 1.0))
            recharge = runoff * (0.10 + 0.20 * min(c["aridity_index"], 1.0))
            volume_km3 = runoff * rs.area_km2 / 1e6
            per_capita = volume_km3 * 1e9 / rs.population if rs.population > 0 else None
            stress = None
            if per_capita is not None:
                stress = ("absolute_scarcity" if per_capita < 500 else "scarcity" if per_capita < 1000
                        else "stress" if per_capita < 1700 else "sufficient")
            ai = c["aridity_index"]
            out[rid] = {
                "evapotranspiration_mm": et, "runoff_mm": runoff, "runoff_volume_km3": volume_km3,
                "groundwater_recharge_mm": recharge, "snow_fraction": snow_share,
                "water_availability_index": float(np.clip(runoff / 800.0, 0, 1)),
                "water_per_capita_m3": per_capita, "water_stress_class": stress,
                "aridity_class": ("hyper-arid" if ai < 0.05 else "arid" if ai < 0.2 else "semi-arid" if ai < 0.5
                                else "dry sub-humid" if ai < 0.65 else "humid"),
                "drought_risk_index": c["drought_risk_index"], "flood_risk_index": c["flood_risk_index"],
                "river_length_km": ctx.world.layer_total("rivers", rid), "lake_area_km2": ctx.world.layer_total("lakes", rid),
            }
        glob = {"total_runoff_km3": float(sum(v["runoff_volume_km3"] for v in out.values()))}
        warn = [] if "rivers" in ctx.world.layers else ["Rivers layer missing: river_length_km is 0 (optional)."]
        return ModuleOutput(out, glob, self.make_meta(ctx, warn, time.time() - t0))

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["runoff_mm"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Geology & natural hazards
# --------------------------------------------------------------------------------------
@register_module
class GeologyModule(SimulationModule):
    name = "geology"
    depends_on = ("geographic", "climate")
    feedback_from = ("ecosystem",)
    tau_years = 50.0
    state_scale = 0.05
    sources = ("Plate boundaries layer (optional)", "Volcano layer (optional)", "Climate-driven soil and erosion proxies")
    assumptions = (
        "Tectonic plates stay fixed in space: a relocated region inherits the seismic setting of its NEW position.",
        "Hazard indices are distance-decay proxies (earthquakes: 150 km scale, volcanoes: count within 200 km), not probabilistic hazard maps.",
        "Mineral and energy resources stay attached to the relocated region (properties.resources).",
        "Erosion risk combines rainfall erosivity, relief and vegetation cover (RUSLE-like proxy).",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim = ctx.results["climate"]
        prev_eco = ctx.previous.get("ecosystem")
        plates, volcanoes = ctx.world.kdtree("plate_boundaries"), ctx.world.kdtree("volcanoes")
        warn = []
        if plates is None:
            warn.append("plate_boundaries layer not loaded: seismic indices unavailable (call engine.load_layer('plate_boundaries')).")
        if volcanoes is None:
            warn.append("volcanoes layer missing: volcanic indices unavailable (optional).")
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs, c = ctx.world.sample(rid), clim.regions[rid]
            xyz = lonlat_to_xyz(rs.lon, rs.lat)
            dist = seismic = n_volc = volc = None
            setting = "unknown"
            if plates is not None:
                chord, _ = plates.query(xyz)
                d = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0, 1))
                dist, seismic = float(d.min()), float((np.exp(-d / 150.0) * rs.w).sum())
                setting = "plate_boundary_zone" if dist < 100 else "near_boundary" if dist < 500 else "intraplate"
            if volcanoes is not None:
                ids = set()
                for hits in volcanoes.query_ball_point(xyz, 2.0 * math.sin(200.0 / EARTH_RADIUS_KM / 2.0)):
                    ids.update(hits)
                n_volc = len(ids)
                volc = float(1.0 - math.exp(-n_volc / 3.0))
            t_ann, p_ann = c["temperature_c"], c["precipitation_mm"]
            soil = float(soil_quality(np.array(t_ann), np.array(p_ann)))
            veg = prev_eco.regions[rid]["vegetation_cover"] if prev_eco and rid in prev_eco.regions else float(np.clip(c["aridity_index"] / 1.2, 0.05, 0.9))
            erosivity = float(np.clip(p_ann / 2500.0, 0, 1) * (1.0 + 0.5 * np.clip(max(c["monthly_precipitation_mm"]) * 12 / max(p_ann, 1) - 1, 0, 1)))
            slope = float(np.clip(rs.elev_std / 800.0 + rs.elev_mean / 6000.0, 0, 1))
            erosion = float(np.clip(erosivity * (0.3 + 0.7 * slope) * (1.0 - 0.8 * veg), 0, 1))
            x = float(np.clip(c["aridity_index"] / 0.65, 0, 1))
            degradation = float(np.clip((1 - x) * min(1.0, x / 0.15) * (1.0 - veg) * 1.2, 0, 1))
            out[rid] = {
                "distance_to_plate_boundary_km": dist, "seismic_hazard_index": seismic, "tectonic_setting": setting,
                "volcanoes_within_200km": n_volc, "volcanic_hazard_index": volc, "soil_quality_index": soil,
                "erosion_risk_index": erosion, "land_degradation_risk_index": degradation,
                "mean_elevation_m": rs.elev_mean, "relief_std_m": rs.elev_std,
                "natural_resources": rs.properties.get("resources"),
            }
        return ModuleOutput(out, {}, self.make_meta(ctx, warn, time.time() - t0))

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["erosion_risk_index"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Ecosystem & biodiversity
# --------------------------------------------------------------------------------------
_FOREST_COVER = {"tropical_rainforest": 0.9, "tropical_seasonal_forest": 0.65, "temperate_rainforest": 0.85,
                "temperate_seasonal_forest": 0.7, "boreal_forest": 0.75, "mediterranean_woodland": 0.35,
                "shrubland_savanna": 0.12, "temperate_grassland": 0.05, "tundra": 0.02, "polar_ice": 0.0,
                "desert": 0.0}


def classify_biome(t_ann: float, p_ann: float, koppen: str = "") -> str:
    """Whittaker-style biome from mean annual temperature (deg C) and precipitation (mm)."""
    if t_ann < -12:
        return "polar_ice"
    if t_ann < -5:
        return "tundra"
    if t_ann < 4:
        return "boreal_forest" if p_ann >= 250 else "tundra"
    if koppen.startswith("Cs"):
        return "mediterranean_woodland"
    if t_ann < 18:
        return "desert" if p_ann < 250 else "temperate_grassland" if p_ann < 500 else (
            "temperate_seasonal_forest" if p_ann < 1500 else "temperate_rainforest")
    if p_ann < 250:
        return "desert"
    if p_ann < 800:
        return "shrubland_savanna"
    return "tropical_seasonal_forest" if p_ann < 2000 else "tropical_rainforest"


@register_module
class EcosystemModule(SimulationModule):
    name = "ecosystem"
    depends_on = ("geographic", "climate", "hydrology")
    tau_years = 60.0
    state_scale = 25.0
    sources = ("Climate module output", "Miami NPP model (Lieth 1975)", "Species-area relationship")
    assumptions = (
        "Biomes follow current climate (equilibrium vegetation); real vegetation lags climate by decades to centuries.",
        "Species richness scales with NPP and area^0.25; extinction risk grows with climate mismatch to the baseline niche.",
        "Dispersal barriers and soil legacy are ignored; migration is expressed as the distance needed to track climate.",
        "Agricultural suitability is a crop-generic index (growing degree days, frost-free season, water, soil, relief).",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim, hyd = ctx.results["climate"], ctx.results["hydrology"]
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs, c, h = ctx.world.sample(rid), clim.regions[rid], hyd.regions[rid]
            t, p = c["temperature_c"], c["precipitation_mm"]
            biome = classify_biome(t, p, c["koppen"])
            npp_t = 3000.0 / (1.0 + math.exp(1.315 - 0.119 * t))
            npp_p = 3000.0 * (1.0 - math.exp(-0.000664 * p))
            npp = float(min(npp_t, npp_p))                                  # g dry matter / m2 / yr
            veg = float(np.clip(npp / 1000.0, 0.02, 1.0))
            forest = _FOREST_COVER.get(biome, 0.0)
            area0 = ctx.world.baseline_area.get(rid, rs.area_km2) or rs.area_km2
            area_factor = (max(rs.area_km2, 1e-6) / max(area0, 1e-6)) ** 0.25
            richness = float(100.0 * np.clip(npp / 2500.0, 0, 1) ** 0.7 * area_factor)
            b = ctx.base_region("climate", rid)
            mismatch = 0.0
            velocity = None
            if b is not None:
                mismatch = math.sqrt(((t - b["temperature_c"]) / 4.0) ** 2 + (math.log(max(p, 1.0) / max(b["precipitation_mm"], 1.0)) / 0.5) ** 2)
                shift_km = abs(t - b["temperature_c"]) / 0.0045            # ~0.5 deg C per degree of latitude
                velocity = shift_km / ctx.horizon_years if ctx.horizon_years > 0 else None
            extinction = float(np.clip(1.0 - math.exp(-0.35 * mismatch) + (1.0 - area_factor), 0, 1))
            t_m = np.array(c["monthly_temperature_c"])
            gdd = float(np.sum(np.maximum(t_m - 5.0, 0.0) * 30.4))
            frost_free = int((t_m > 2.0).sum())
            ai = c["aridity_index"]
            temp_f = float(smoothstep(gdd, 600, 2000) * (1.0 - _clip01((c["temperature_warmest_month_c"] - 35.0) / 10.0)))
            water_f = float(_clip01(ai / 0.8) ** 0.7 * (1.0 - 0.5 * _clip01((ai - 4.0) / 4.0)))
            season_f = min(frost_free / 6.0, 1.0)
            soil_f = float(soil_quality(np.array(t), np.array(p)))
            slope_f = 1.0 - float(np.clip(rs.elev_std / 1000.0 + max(rs.elev_mean - 2000.0, 0.0) / 3000.0, 0, 0.8))
            suit = float(max(temp_f * water_f * season_f, 0.0) ** (1 / 3) * (0.5 + 0.5 * soil_f) * slope_f)
            out[rid] = {
                "biome": biome, "net_primary_productivity_gm2": npp, "vegetation_cover": veg, "forest_cover_fraction": forest,
                "biodiversity_index": richness, "extinction_risk_index": extinction, "climate_mismatch": mismatch,
                "climate_velocity_km_per_year": velocity, "growing_degree_days": gdd, "frost_free_months": frost_free,
                "agricultural_suitability": suit, "arable_potential_km2": float(rs.area_km2 * suit * 0.45),
                "wildlife_habitat_index": float(0.6 * veg + 0.4 * richness / 100.0),
                "water_stress_class": h["water_stress_class"],
            }
        return ModuleOutput(out, {}, self.make_meta(ctx, runtime=time.time() - t0))

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["net_primary_productivity_gm2"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Time axis, deltas and summaries
# --------------------------------------------------------------------------------------
def _blend_value(b: Any, s: Any, r: float) -> Any:
    if isinstance(b, bool) or isinstance(s, bool) or b is None or s is None:
        return s if r >= 0.5 else b
    if isinstance(b, int) and isinstance(s, int):
        return round(b + (s - b) * r)            # counts stay integers
    if isinstance(b, (int, float)) and isinstance(s, (int, float)):
        return b + (s - b) * r
    if isinstance(b, list) and isinstance(s, list) and len(b) == len(s):
        return [_blend_value(x, y, r) for x, y in zip(b, s)]
    if isinstance(b, dict) and isinstance(s, dict):
        return {k: _blend_value(b.get(k), v, r) for k, v in s.items()}
    return s if r >= 0.5 else b


def blend_outputs(base: ModuleOutput, scn: ModuleOutput, years: float, tau: float) -> ModuleOutput:
    """State at `years` after the change: baseline + (equilibrium - baseline) * (1 - exp(-t / tau))."""
    r = 1.0 - math.exp(-max(years, 0.0) / max(tau, 1e-6))
    regions = {rid: (_blend_value(base.regions[rid], rec, r) if rid in base.regions else rec) for rid, rec in scn.regions.items()}
    return ModuleOutput(regions, scn.globals, scn.meta)


def compute_delta(base: ModuleOutput, scn: ModuleOutput) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for rid, rec in scn.regions.items():
        b = base.regions.get(rid)
        if b is None:
            continue
        d, changed = {}, {}
        for k, v in rec.items():
            bv = b.get(k)
            if isinstance(v, bool) or isinstance(bv, bool):
                if v != bv:
                    changed[k] = [bv, v]
            elif isinstance(v, (int, float)) and isinstance(bv, (int, float)):
                d[k] = v - bv
            elif isinstance(v, str) and v != bv:
                changed[k] = [bv, v]
        if changed:
            d["_changed"] = changed
        out[rid] = d
    return out


def assess_confidence(module: SimulationModule, mode: str, horizon: float, max_years: dict, has_gaps: bool) -> tuple[str, list[str]]:
    """Parametric models never exceed 'medium'; long horizons and missing data lower it to 'low'."""
    warns: list[str] = []
    conf = "medium" if mode == "scientific_simulation" else "low" if mode == "ai_prediction" else "medium"
    if mode == "instant_analysis":
        warns.append("Instant analysis uses fast heuristic estimates; run scientific_simulation for uncertainty ranges.")
    limit = max_years.get(module.name)
    if limit is not None and horizon > limit:
        conf = "low"
        warns.append(f"Horizon {horizon:g} y exceeds the reliable range of {module.name} ({limit} y): treat as indicative only.")
    if has_gaps:
        conf = "low"
    return conf, warns


def build_summary(scn: dict[str, ModuleOutput], delta: dict[str, dict], world: WorldView, ebm: Optional[dict]) -> dict:
    s: dict[str, Any] = {}
    clim_d = delta.get("climate", {})
    moved = {rid: d for rid, d in clim_d.items() if abs(d.get("temperature_c", 0)) > 1e-9 or abs(d.get("precipitation_mm", 0)) > 1e-9}
    def top(metric: str, module: str, n: int = 8, reverse: bool = True) -> list[dict]:
        rows = [(rid, d[metric]) for rid, d in delta.get(module, {}).items() if d.get(metric) is not None]
        rows.sort(key=lambda x: x[1], reverse=reverse)
        return [{"region_id": r, "name": str(world.regions.at[r, "name"]), "delta": float(v)} for r, v in rows[:n]]
    if moved:
        s["largest_warming"] = top("temperature_c", "climate")
        s["largest_cooling"] = top("temperature_c", "climate", reverse=False)
        s["largest_precipitation_change"] = sorted(top("precipitation_mm", "climate", 500), key=lambda x: -abs(x["delta"]))[:8]
    if "ecosystem" in delta:
        s["largest_biodiversity_loss"] = top("biodiversity_index", "ecosystem", reverse=False)
        s["agricultural_suitability_gain"] = top("agricultural_suitability", "ecosystem")
        s["agricultural_suitability_loss"] = top("agricultural_suitability", "ecosystem", reverse=False)
    zone_changes = [rid for rid, d in clim_d.items() if "koppen" in d.get("_changed", {})]
    s["regions_with_climate_zone_change"] = len(zone_changes)
    s["climate_zone_changes"] = [{"region_id": r, "name": str(world.regions.at[r, "name"]),
                                "from": clim_d[r]["_changed"]["koppen"][0], "to": clim_d[r]["_changed"]["koppen"][1]} for r in zone_changes[:30]]
    biome_changes = [rid for rid, d in delta.get("ecosystem", {}).items() if "biome" in d.get("_changed", {})]
    s["regions_with_biome_change"] = len(biome_changes)
    if ebm:
        s["energy_balance_model"] = ebm
    return s


# --------------------------------------------------------------------------------------
# Background jobs
# --------------------------------------------------------------------------------------
@dataclass
class Job:
    job_id: str
    status: str = "queued"            # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    error: Optional[str] = None
    result: Any = None
    cancel_flag: bool = False


class JobManager:
    """Runs heavy simulations in a small thread pool so HTTP requests return immediately."""

    def __init__(self, max_workers: int = 2, ttl_minutes: float = 60.0):
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="sim-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.ttl = ttl_minutes * 60.0

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
        """fn must accept a `progress` keyword: progress(fraction, message) (raises if cancelled)."""
        self.purge()
        job = Job(uuid.uuid4().hex[:12])
        with self._lock:
            self._jobs[job.job_id] = job

        def progress(fraction: float, message: str = "") -> None:
            if job.cancel_flag:
                raise SimulationCancelled("Job cancelled")
            job.progress, job.message = float(fraction), message

        def runner() -> None:
            job.status = "running"
            try:
                job.result = fn(*args, progress=progress, **kwargs)
                job.status, job.progress = "done", 1.0
            except SimulationCancelled:
                job.status = "cancelled"
            except Exception as exc:  # noqa: BLE001 - reported to the client
                logger.exception("Simulation job %s failed", job.job_id)
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                job.finished_at = time.time()

        self._pool.submit(runner)
        return job.job_id

    def status(self, job_id: str, include_result: bool = False) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job {job_id}")
        d = {"job_id": job.job_id, "status": job.status, "progress": job.progress, "message": job.message,
            "created_at": job.created_at, "finished_at": job.finished_at, "error": job.error}
        if include_result and job.status == "done":
            res = job.result
            d["result"] = res.to_dict() if hasattr(res, "to_dict") else res
        return d

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job and job.status in ("queued", "running"):
            job.cancel_flag = True
            return True
        return False

    def purge(self) -> None:
        now = time.time()
        with self._lock:
            for jid in [j for j, job in self._jobs.items() if job.finished_at and now - job.finished_at > self.ttl]:
                del self._jobs[jid]


# --------------------------------------------------------------------------------------
# Coupled simulation engine
# --------------------------------------------------------------------------------------
class SimulationEngine:
    """Orchestrates module execution, feedback iteration, baseline comparison, time axis and uncertainty."""

    def __init__(self, geo: GeographicEngine, settings: Optional[dict] = None, registry: Optional[ModuleRegistry] = None,
                analysis_hook: Optional[Callable[[SimulationResult], Optional[dict]]] = None):
        self.geo = geo
        self.settings = settings if settings is not None else geo.settings
        self.registry = registry or default_registry
        self.analysis_hook = analysis_hook
        hp = cfg(self.settings, "simulation", "heavy_task_policy", default={})
        self.jobs = JobManager(hp.get("max_concurrent_jobs", 2), hp.get("job_result_ttl_minutes", 60))
        self.seed = int(cfg(self.settings, "analysis", "random_seed", default=42))
        self._baseline_cache: dict[tuple, tuple[dict[str, ModuleOutput], WorldView]] = {}
        self._lock = threading.Lock()

    # ---- configuration helpers
    def available_modules(self) -> list[dict]:
        mods = cfg(self.settings, "simulation", "modules", default={})
        out = []
        for name in self.registry.names():
            m = self.registry.get(name)
            conf = mods.get(name, {})
            out.append({"name": name, "enabled": bool(conf.get("enabled", True)),
                        "depends_on": list(conf.get("depends_on", m.depends_on)), "resolution_deg": conf.get("resolution_deg"),
                        "tau_years": m.tau_years})
        return out

    def _plan(self, requested: Optional[Sequence[str]]) -> tuple[list[str], list[str]]:
        """Return (execution order, warnings). Dependencies are added automatically."""
        warns: list[str] = []
        mods_cfg = cfg(self.settings, "simulation", "modules", default={})
        registered = set(self.registry.names())
        if requested:
            wanted = list(requested)
        else:
            wanted = [n for n in mods_cfg if mods_cfg[n].get("enabled")] or list(registered)
        for n in list(wanted):
            if n not in registered:
                warns.append(f"Module '{n}' is not registered (is society.py imported?) and was skipped.")
                wanted.remove(n)

        def deps_of(name: str) -> list[str]:
            m = self.registry.get(name)
            # union of the class-level and settings.json dependencies, so the settings can only add to them
            d = list(dict.fromkeys(list(m.depends_on if m else ()) + list(mods_cfg.get(name, {}).get("depends_on", []))))
            return [x for x in d if x != "geographic"]

        order: list[str] = []
        state: dict[str, int] = {}

        def visit(n: str) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise SimulationError(f"Circular dependency involving '{n}'. Use feedback_from for feedback loops.")
            state[n] = 1
            for d in deps_of(n):
                if d not in registered:
                    warns.append(f"'{n}' depends on unregistered module '{d}'.")
                    continue
                if d not in wanted:
                    warns.append(f"Added '{d}' because '{n}' depends on it.")
                    wanted.append(d)
                visit(d)
            state[n] = 2
            order.append(n)

        for n in list(wanted):
            visit(n)
        return order, warns

    def _mode_config(self, mode: str) -> dict:
        if mode not in MODES:
            raise SimulationError(f"mode must be one of {MODES}")
        mc = cfg(self.settings, "simulation", "modes", mode, default={})
        unc = cfg(self.settings, "uncertainty", default={})
        n_mc = int(unc.get("samples", 100)) if unc.get("enabled", True) else 1
        if mode == "instant_analysis":
            return {"max_points": 24, "samples": 1, "ebm": False, "resolution_scale": 1.0, "timeout": mc.get("max_runtime_seconds", 15)}
        if mode == "scientific_simulation":
            return {"max_points": 96, "samples": max(1, n_mc), "ebm": True, "resolution_scale": 0.5, "timeout": mc.get("max_runtime_seconds", 300)}
        return {"max_points": 96, "samples": max(1, min(n_mc, 40)), "ebm": True, "resolution_scale": 0.5, "timeout": mc.get("max_runtime_seconds", 120)}

    def _make_world(self, which: str, mc: dict, baseline_area: Optional[dict] = None) -> WorldView:
        g = self.geo
        with g._lock:
            regions = (g.regions if which == "current" else g.original).copy()
            layers = {k: v.copy() for k, v in (g.layers if which == "current" else g.original_layers).items()}
            for name in ("plate_boundaries", "volcanoes"):  # fixed layers are shared by both worlds
                if name in g.layers:
                    layers[name] = g.layers[name]
            coast = g.coast_index(which)
        base_res = float(cfg(self.settings, "simulation", "modules", "climate", "resolution_deg", default=2.0) or 2.0)
        return WorldView(which, regions, coast, layers, max(base_res * mc["resolution_scale"], 0.25), mc["max_points"], self.seed, baseline_area)

    # ---- one world, coupled loop
    def _evaluate(self, world: WorldView, order: list[str], mode: str, params: ClimateParams, horizon: float,
                baseline: Optional[dict[str, ModuleOutput]], extras: dict, check: Callable[[], None],
                progress: Callable[[float, str], None], p0: float, p1: float) -> tuple[dict[str, ModuleOutput], dict]:
        modules = [self.registry.get(n) for n in order]
        coupling = cfg(self.settings, "simulation", "coupling", default={})
        feedback = any(m.feedback_from for m in modules if m) and coupling.get("allow_feedback_loops", True)
        max_iter = int(coupling.get("max_iterations", 5)) if feedback else 1
        tol = float(coupling.get("convergence_tolerance", 0.01))
        previous: dict[str, ModuleOutput] = {}
        residual, results, it = float("inf"), {}, 0
        for it in range(1, max_iter + 1):
            ctx = SimulationContext(world, self.settings, mode, params, horizon, it, {}, previous, baseline, extras, check)
            for k, m in enumerate(modules):
                check()
                t0 = time.time()
                out = m.run(ctx)
                if out.meta:
                    out.meta.runtime_s = time.time() - t0
                ctx.results[m.name] = out
                progress(p0 + (p1 - p0) * ((it - 1 + (k + 1) / len(modules)) / max_iter), f"{world.label}: {m.name} (iteration {it})")
            results = ctx.results
            if not feedback:
                residual = 0.0
                break
            diffs = []
            for m in modules:
                v_new, v_old = m.state_vector(results[m.name]), (m.state_vector(previous[m.name]) if m.name in previous else None)
                if v_new is not None and v_old is not None and v_new.shape == v_old.shape:
                    diffs.append(float(np.max(np.abs(v_new - v_old))) / m.state_scale)
            residual = max(diffs) if diffs else float("inf")
            previous = results
            if it > 1 and residual < tol:
                break
        return results, {"iterations": it, "residual": residual, "converged": residual < tol or not feedback}

    # ---- public API
    def run(self, mode: str = "instant_analysis", modules: Optional[Sequence[str]] = None, horizon_years: Optional[float] = None,
            write_back: bool = True, progress: Optional[Callable[[float, str], None]] = None) -> SimulationResult:
        """Run baseline + scenario, compute deltas and return the state `horizon_years` after the change."""
        started = time.time()
        progress = progress or (lambda f, m="": None)
        horizon = float(horizon_years if horizon_years is not None else cfg(self.settings, "time", "default_horizon_years", default=10))
        self.geo.ensure_loaded()
        report = self.geo.validate_for_simulation()
        if not report.ok:
            raise SimulationInputError("World state failed validation: " + "; ".join(i.message for i in report.errors[:3]), report)
        mc = self._mode_config(mode)
        order, warnings = self._plan(modules)
        if not order:
            raise SimulationError("No simulation modules are enabled")
        deadline = started + float(mc["timeout"])

        def check() -> None:
            if time.time() > deadline:
                raise SimulationTimeout(f"{mode} exceeded {mc['timeout']} s; use a background job or a cheaper mode")

        params = ClimateParams.sample(mc["samples"], self.seed) if mc["samples"] > 1 else ClimateParams.nominal()
        progress(0.01, "preparing worlds")
        base_area = {rid: float(a) for rid, a in self.geo.original["area_km2"].items() if a == a}
        key = (self.geo.original_version, mode, tuple(order), mc["samples"], self.seed)
        base_world = self._make_world("original", mc, base_area)
        cached = self._baseline_cache.get(key)
        if cached:
            base_results, base_world = cached
        else:
            base_results, _ = self._evaluate(base_world, order, mode, params, horizon, None, {}, check, progress, 0.02, 0.35)
            self._baseline_cache = {key: (base_results, base_world)}      # keep only the latest baseline

        diff = self.geo.diff_from_original()
        ebm_info: Optional[dict] = None
        extras: dict = {}
        if not diff:
            scn_world, scn_results, conv = base_world, base_results, {"iterations": 0, "residual": 0.0, "converged": True}
            warnings.append("The world is identical to the original Earth: all deltas are zero.")
        else:
            scn_world = self._make_world("current", mc, base_area)
            if mc["ebm"]:
                progress(0.36, "energy-balance climate model")
                ebm = EnergyBalanceModel(90)
                t_base = ebm.solve(base_world.land_fraction(ebm.n, 1.0))
                t_scn = ebm.solve(scn_world.land_fraction(ebm.n, 1.0))
                extras["zonal_anomaly"] = (ebm.lat_deg, t_scn - t_base)
                ebm_info = {"baseline": ebm.summary(t_base), "scenario": ebm.summary(t_scn),
                            "global_mean_change_c": float(t_scn.mean() - t_base.mean()),
                            "note": "Zonal-mean response of a 1-D energy-balance model to the changed land/ocean distribution."}
            scn_results, conv = self._evaluate(scn_world, order, mode, params, horizon, base_results, extras, check, progress, 0.4, 0.95)
        if not conv["converged"]:
            warnings.append(f"Feedback loops did not converge (residual {conv['residual']:.3g}); results are indicative.")

        # time axis, deltas, metadata
        max_years = cfg(self.settings, "time", "max_reliable_horizon_years", default={})
        at_horizon: dict[str, ModuleOutput] = {}
        meta: dict[str, dict] = {}
        for name in order:
            mod = self.registry.get(name)
            at_horizon[name] = blend_outputs(base_results[name], scn_results[name], horizon, mod.tau_years) if horizon >= 0 else scn_results[name]
            m = scn_results[name].meta or ResultMeta(name)
            gaps = bool(m.warnings and any("not loaded" in w for w in m.warnings))
            m.confidence, extra = assess_confidence(mod, mode, horizon, max_years, gaps)
            m.warnings = list(dict.fromkeys(list(m.warnings) + extra))
            m.horizon_years, m.mode = horizon, mode
            prov = self.geo.client.provenance
            m.data_sources = list(dict.fromkeys(list(m.data_sources) + [f"{v['source']} ({v['status']}, {v['fetched_at']})" for v in prov.values()][:3]))
            m.data_time = max((v["fetched_at"] for v in prov.values()), default=None)
            meta[name] = asdict(m)
        delta = {n: compute_delta(base_results[n], at_horizon[n]) for n in order}

        if write_back:
            self._write_back(base_results, scn_results)
        result = SimulationResult(
            run_id=uuid.uuid4().hex[:12], created_at=utc_now(), mode=mode, horizon_years=horizon, modules=order,
            scenario={n: at_horizon[n].regions for n in order}, baseline={n: base_results[n].regions for n in order},
            delta=delta, equilibrium={n: scn_results[n].regions for n in order},
            module_globals={n: scn_results[n].globals for n in order}, meta=meta,
            summary=build_summary(at_horizon, delta, scn_world, ebm_info), convergence=conv, warnings=warnings,
            provenance=copy.deepcopy(self.geo.client.provenance), world_version=self.geo.version, runtime_s=time.time() - started)
        if mode == "ai_prediction":
            if self.analysis_hook:
                predicted = self.analysis_hook(result)
                if predicted:
                    result.summary["ai_prediction"] = predicted
                    for m in result.meta.values():
                        m["kind"] = "predicted"
            else:
                result.warnings.append("ai_prediction: no analysis hook registered; returned the scientific result without ML predictions.")
        progress(1.0, "done")
        return result

    def run_timeline(self, horizons: Optional[Sequence[float]] = None, mode: str = "instant_analysis",
                    modules: Optional[Sequence[str]] = None,
                    progress: Optional[Callable[[float, str], None]] = None) -> dict[str, SimulationResult]:
        """Results after 1, 10, 100... years (keys are strings). The baseline and equilibrium are computed once."""
        hs = list(horizons or cfg(self.settings, "time", "available_horizons_years", default=[1, 10, 50, 100]))
        out: dict[str, SimulationResult] = {}
        for i, h in enumerate(hs):
            out[str(h)] = self.run(mode=mode, modules=modules, horizon_years=h, write_back=(i == len(hs) - 1),
                                progress=(lambda f, m="", i=i: progress((i + f) / len(hs), m)) if progress else None)
        return out

    def submit(self, **kwargs: Any) -> str:
        """Start a background run (use for scientific_simulation / ai_prediction). Returns a job id."""
        return self.jobs.submit(lambda progress, **kw: self.run(progress=progress, **kw), **kwargs)

    def _write_back(self, base: dict[str, ModuleOutput], scn: dict[str, ModuleOutput]) -> None:
        """Store the Koeppen class in the unified data model (the 'Climate' attribute of each region)."""
        if "climate" not in scn:
            return
        with self.geo._lock:
            for frame, res in ((self.geo.original, base), (self.geo.regions, scn)):
                for rid, rec in res["climate"].regions.items():
                    if rid in frame.index:
                        frame.at[rid, "climate"] = rec["koppen"]