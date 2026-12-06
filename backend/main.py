"""
main.py - FastAPI application of World Simulator: connects the geographic, simulation, society, analysis and
scenario modules to the frontend.

Run from the project root:   uvicorn backend.main:app --reload      (or: python -m backend.main)
Interactive API docs:        http://localhost:8000/docs

Design notes
------------
* One shared world per server process (single user / single worker). Deploy with workers = 1.
* Earth data loads in a background thread at startup; /api/health reports "loading" | "ready" | "error".
* Heavy simulations (anything but instant_analysis) run as background jobs: POST /api/simulate returns 202
with a job id, then poll GET /api/jobs/{id}.
* Modifying endpoints answer 409 when a change would overlap other regions and a decision is needed
(the body lists the options); otherwise the active scenario is autosaved when autosave is enabled.
* Optional API_KEY in .env protects every POST/PUT/DELETE (header X-API-Key). There is no user login.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv

load_dotenv()  # must run before the engines read their configuration from the environment

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import society  # noqa: E402,F401  (importing registers the population/infrastructure/economy/geopolitics modules)
from .analysis import AnalysisEngine  # noqa: E402
from .geographic import (DataUnavailableError, GeographicEngine, GeographicError, OperationRejectedError, RegionNotFoundError, cfg,  # noqa: E402
                        jsonable, load_settings)
from .scenarios import (ScenarioError, ScenarioFormatError, ScenarioLimitError, ScenarioManager, ScenarioNotFound)  # noqa: E402
from .simulation import SimulationEngine, SimulationError, SimulationInputError, SimulationResult, SimulationTimeout  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("world_simulator.main")
VERSION = "0.1.0"
Policy = Literal["ask_user", "keep_original", "keep_moved", "merge", "reject"]


# --------------------------------------------------------------------------------------
# Shared services
# --------------------------------------------------------------------------------------
class Services:
    """All engines of the running server plus the loading state and a small cache of recent results."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.geo = GeographicEngine(settings)
        self.analysis = AnalysisEngine(settings, geo=self.geo)
        self.sim = SimulationEngine(self.geo, settings, analysis_hook=self.analysis.as_hook())
        self.scenarios = ScenarioManager(self.geo, self.sim, self.analysis, settings)
        self.status, self.error = "loading", None
        self.results: "OrderedDict[str, SimulationResult]" = OrderedDict()
        self.sync_slot = threading.BoundedSemaphore(1)         # one synchronous (instant) run at a time

    def remember(self, result: SimulationResult) -> None:
        self.results[result.run_id] = result
        while len(self.results) > 20:
            self.results.popitem(last=False)

    def result(self, run_id: Optional[str]) -> SimulationResult:
        if not self.results:
            raise HTTPException(404, "No simulation result in memory yet; run POST /api/simulate first")
        if run_id is None:
            return next(reversed(self.results.values()))
        if run_id not in self.results:
            raise HTTPException(404, f"Result '{run_id}' is not in memory (only the last 20 runs are kept)")
        return self.results[run_id]


def bootstrap(svc: Services) -> None:
    """Load the Earth data (network access) without blocking the server start."""
    try:
        svc.geo.load_earth(include_cities=True, include_rivers=True, include_lakes=True)
        datasets = cfg(svc.settings, "data_sources", "natural_earth", "datasets", default={})
        for name in ("plate_boundaries", "volcanoes"):                  # optional hazard layers, only if configured
            if name in datasets:
                try:
                    svc.geo.load_layer(name, parented=False)
                except Exception as exc:  # a missing optional layer must not stop the server
                    logger.warning("Optional layer %s not loaded: %s", name, exc)
        svc.status = "ready"
        logger.info("Earth data ready")
    except Exception as exc:  # noqa: BLE001
        svc.status, svc.error = "error", f"{type(exc).__name__}: {exc}"
        logger.exception("Could not load Earth data")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc, app.state.init_error = None, None
    try:
        svc = Services(load_settings())
        app.state.svc = svc
        if os.getenv("PRELOAD_EARTH", "true").lower() in ("1", "true", "yes"):
            threading.Thread(target=bootstrap, args=(svc,), daemon=True, name="earth-loader").start()
        else:
            svc.status = "idle"
    except Exception as exc:  # noqa: BLE001  (e.g. object storage misconfigured): keep serving /api/health
        app.state.init_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Service initialisation failed")
    yield


app = FastAPI(title="World Simulator", version=VERSION, description="Interactive Earth digital twin and world scenario platform", lifespan=lifespan)


def S(ready: bool = True) -> Services:
    svc: Optional[Services] = app.state.svc
    if svc is None:
        raise HTTPException(503, f"Server failed to initialise: {app.state.init_error}")
    if ready and svc.status != "ready":
        raise HTTPException(503, f"Earth data is {svc.status}" + (f": {svc.error}" if svc.error else "; retry in a few seconds"))
    return svc


def J(obj: Any, status: int = 200, headers: Optional[dict] = None) -> Response:
    return Response(json.dumps(jsonable(obj), separators=(",", ":")), status_code=status, media_type="application/json", headers=headers)


def committed(svc: Services, res: dict) -> Response:
    """Common answer of modifying endpoints: 409 when a decision is needed, otherwise autosave and 200."""
    if res.get("requires_decision") or res.get("rejected"):
        return J(res, 409)
    try:
        res["autosaved"] = svc.scenarios.maybe_autosave()
    except Exception as exc:  # noqa: BLE001  (the modification itself succeeded)
        res["autosaved"] = False
        res["autosave_error"] = str(exc)
    return J(res)


# --------------------------------------------------------------------------------------
# Middleware: CORS, gzip, API key, rate limit
# --------------------------------------------------------------------------------------
_origins = [o.strip() for o in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if o.strip()] or ["http://localhost:8000", "http://127.0.0.1:8000"]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"], expose_headers=["ETag"])
app.add_middleware(GZipMiddleware, minimum_size=1000)
_hits: dict[str, deque] = {}


@app.middleware("http")
async def guard(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api"):
        key = os.getenv("API_KEY", "")
        if key and request.method in ("POST", "PUT", "PATCH", "DELETE") and not secrets.compare_digest(request.headers.get("x-api-key", ""), key):
            return Response('{"detail":"Invalid or missing X-API-Key"}', 401, media_type="application/json")
        svc = app.state.svc
        limit = int(cfg(svc.settings, "limits", "rate_limit_per_minute", default=120)) if svc else 120
        ip, now = (request.client.host if request.client else "?"), time.time()
        q = _hits.setdefault(ip, deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return Response('{"detail":"Rate limit exceeded"}', 429, media_type="application/json", headers={"Retry-After": "10"})
        q.append(now)
        if len(_hits) > 5000:
            _hits.clear()
    return await call_next(request)


# --------------------------------------------------------------------------------------
# Error mapping
# --------------------------------------------------------------------------------------
def _err(status: int):
    def handler(request: Request, exc: Exception) -> Response:
        return J({"detail": str(exc), "type": type(exc).__name__}, status)
    return handler


for _exc, _code in ((RegionNotFoundError, 404), (ScenarioNotFound, 404), (OperationRejectedError, 409), (GeographicError, 400), (ScenarioLimitError, 413),
                    (ScenarioFormatError, 422), (ScenarioError, 400), (SimulationTimeout, 504), (SimulationError, 400), (DataUnavailableError, 503), (ValueError, 400)):
    app.add_exception_handler(_exc, _err(_code))


@app.exception_handler(SimulationInputError)
def _input_error(request: Request, exc: SimulationInputError) -> Response:
    return J({"detail": str(exc), "type": "SimulationInputError", "validation": exc.report.to_dict() if exc.report else None}, 422)


# --------------------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------------------
class Selection(BaseModel):
    region_ids: list[str] = Field(min_length=1, max_length=300, description="Region ids or a continent name")


class RelocateIn(Selection):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)
    rotation_deg: float = 0.0
    move_children: bool = True
    overlap_policy: Optional[Policy] = None


class RotateIn(Selection):
    degrees: float
    overlap_policy: Optional[Policy] = None


class ResizeIn(Selection):
    scale: Optional[float] = Field(default=None, gt=0)
    area_factor: Optional[float] = Field(default=None, gt=0)
    overlap_policy: Optional[Policy] = None


class BufferIn(BaseModel):
    region_id: str
    distance_km: float = Field(ge=-5000, le=5000)
    overlap_policy: Optional[Policy] = None


class GeometryIn(BaseModel):
    region_id: str
    geometry: dict
    overlap_policy: Optional[Policy] = None


class EditGeometryIn(BaseModel):
    region_id: str
    operation: Literal["union", "difference", "intersection"]
    polygon: dict
    overlap_policy: Optional[Policy] = None


class TerrainIn(Selection):
    elevation_offset_m: float = 0.0
    elevation_scale: float = Field(default=1.0, ge=0)
    terrain: Optional[str] = None


class CustomRegionIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    geometry: dict
    region_type: Literal["custom", "country"] = "custom"
    continent: Optional[str] = None
    population: float = Field(default=0, ge=0)
    elevation_mean_m: Optional[float] = None
    elevation_std_m: Optional[float] = None
    properties: Optional[dict] = None
    overlap_policy: Optional[Policy] = None


class CityIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)
    population: float = Field(default=0, ge=0)
    parent_id: Optional[str] = None


class MergeIn(BaseModel):
    region_ids: list[str] = Field(min_length=2, max_length=50)
    name: Optional[str] = None
    new_id: Optional[str] = None


class SplitIn(BaseModel):
    line: list[list[float]] = Field(min_length=2, description="Cut line [[lon, lat], ...]")
    names: Optional[list[str]] = None


class SimulateIn(BaseModel):
    scenario_id: Optional[str] = None
    mode: Literal["instant_analysis", "scientific_simulation", "ai_prediction"] = "instant_analysis"
    horizon_years: Optional[float] = Field(default=None, ge=0, le=1000)
    modules: Optional[list[str]] = None
    background: bool = False
    keep_result: bool = True


class TimelineIn(BaseModel):
    horizons: Optional[list[float]] = Field(default=None, max_length=8)
    mode: Literal["instant_analysis", "scientific_simulation"] = "instant_analysis"
    modules: Optional[list[str]] = None
    region_ids: list[str] = Field(default_factory=list, max_length=50)


class ExplainIn(BaseModel):
    run_id: Optional[str] = None
    question: Optional[str] = Field(default=None, max_length=500)
    region_id: Optional[str] = None
    language: Optional[Literal["vi", "en"]] = None


class PredictIn(BaseModel):
    run_id: Optional[str] = None
    region_id: str
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


class ScenarioCreateIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    from_current: bool = False


class ScenarioMetaIn(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)
    description: Optional[str] = None
    tags: Optional[list[str]] = None


class CompareIn(BaseModel):
    scenario_ids: list[str] = Field(min_length=2, max_length=10)


# --------------------------------------------------------------------------------------
# System
# --------------------------------------------------------------------------------------
@app.get("/api/health", tags=["system"])
def health() -> Response:
    svc: Optional[Services] = app.state.svc
    if svc is None:
        return J({"status": "error", "error": app.state.init_error}, 503)
    out: dict[str, Any] = {"status": svc.status, "error": svc.error, "version": VERSION, "environment": os.getenv("APP_ENV", "development")}
    if svc.status == "ready":
        out.update(regions=len(svc.geo.regions), world_version=svc.geo.version, scenarios=svc.scenarios.status(), provenance=svc.geo.client.provenance,
                ai={"enabled": svc.analysis.cfg.ai_enabled, "ollama_enabled": svc.analysis.cfg.ollama_enabled, "model": svc.analysis.cfg.model})
    return J(out, 200 if svc.status in ("ready", "loading", "idle") else 503)


@app.get("/api/config", tags=["system"])
def frontend_config() -> Response:
    """Configuration for the CesiumJS frontend (the Cesium ion token is meant to be public)."""
    svc = S(ready=False)
    conf = dict(svc.settings.get("frontend", {}))
    conf.pop("cesium", None)
    cesium = dict(cfg(svc.settings, "frontend", "cesium", default={}))
    cesium["ion_token"] = os.getenv(cesium.pop("ion_token_env", "CESIUM_ION_TOKEN"), "")
    return J({"cesium": cesium, **conf, "app": svc.settings.get("app", {}), "limits": svc.settings.get("limits", {})})


@app.post("/api/earth/load", tags=["system"])
def reload_earth(detail: Literal["110m", "50m"] = "110m") -> Response:
    """Reload the original Earth (discards the current world and detaches the active scenario)."""
    svc = S(ready=False)
    info = svc.geo.load_earth(detail=detail, include_cities=True, include_rivers=True, include_lakes=True)
    svc.status, svc.error = "ready", None
    svc.scenarios.active_id = svc.scenarios._saved_hash = None
    return J(info)


# --------------------------------------------------------------------------------------
# Geography: read
# --------------------------------------------------------------------------------------
@app.get("/api/regions", tags=["geography"])
def list_regions(region_type: Optional[str] = None, continent: Optional[str] = None, q: Optional[str] = None) -> Response:
    return J(S().geo.list_regions(region_type, continent, q))


@app.get("/api/regions/{region_id}", tags=["geography"])
def get_region(region_id: str) -> Response:
    geo = S().geo
    return J({**geo.summary(region_id), "properties": geo.get(region_id)["properties"], "children": geo._children_of([region_id])[:50]})


@app.get("/api/regions/{region_id}/neighbors", tags=["geography"])
def neighbors(region_id: str, max_gap_km: float = Query(0, ge=0, le=2000)) -> Response:
    return J(S().geo.neighbors(region_id, max_gap_km))


@app.get("/api/continents", tags=["geography"])
def continents() -> Response:
    return J(S().geo.continents())


@app.get("/api/select", tags=["geography"])
def select_at_point(lon: float = Query(ge=-180, le=180), lat: float = Query(ge=-90, le=90)) -> Response:
    geo = S().geo
    rid = geo.select_at_point(lon, lat)
    return J({"region_id": rid, "region": geo.summary(rid) if rid else None, "distance_to_coast_km": geo.distance_to_coast_km(lon, lat)})


@app.get("/api/geojson", tags=["geography"])
def geojson(request: Request, types: str = "country", original: bool = False) -> Response:
    """Regions as GeoJSON. ETag follows the world version, so unchanged requests answer 304."""
    geo = S().geo
    etag = f'W/"{geo.original_version if original else geo.version}-{int(original)}-{types}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    fc = geo.to_geojson(region_types=[t for t in types.split(",") if t], original=original)
    return J(fc, headers={"ETag": etag, "Content-Type": "application/geo+json"})


@app.get("/api/layers", tags=["geography"])
def layers() -> Response:
    return J({n: len(g) for n, g in S().geo.layers.items()})


@app.get("/api/layers/{name}", tags=["geography"])
def layer(name: str) -> Response:
    return J(S().geo.layer_to_geojson(name))


@app.get("/api/validate", tags=["geography"])
def validate(for_simulation: bool = False) -> Response:
    geo = S().geo
    return J((geo.validate_for_simulation() if for_simulation else geo.validate()).to_dict())


@app.get("/api/history", tags=["geography"])
def history() -> Response:
    return J(S().geo.get_history())


@app.get("/api/diff", tags=["geography"])
def diff() -> Response:
    return J(S().geo.diff_from_original())


@app.get("/api/data-sources", tags=["geography"])
def data_sources() -> Response:
    return J(S(ready=False).geo.client.provenance)


# --------------------------------------------------------------------------------------
# Geography: modify
# --------------------------------------------------------------------------------------
@app.post("/api/modify/relocate", tags=["modify"])
def relocate(b: RelocateIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.relocate(b.region_ids, b.lon, b.lat, b.rotation_deg, b.move_children, b.overlap_policy))


@app.post("/api/modify/rotate", tags=["modify"])
def rotate(b: RotateIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.rotate(b.region_ids, b.degrees, b.overlap_policy))


@app.post("/api/modify/resize", tags=["modify"])
def resize(b: ResizeIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.resize(b.region_ids, b.scale, b.area_factor, b.overlap_policy))


@app.post("/api/modify/buffer", tags=["modify"])
def buffer_region(b: BufferIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.buffer_region(b.region_id, b.distance_km, b.overlap_policy))


@app.post("/api/modify/geometry", tags=["modify"])
def replace_geometry(b: GeometryIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.replace_geometry(b.region_id, b.geometry, b.overlap_policy))


@app.post("/api/modify/edit-geometry", tags=["modify"])
def edit_geometry(b: EditGeometryIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.edit_geometry(b.region_id, b.operation, b.polygon, b.overlap_policy))


@app.post("/api/modify/terrain", tags=["modify"])
def terrain(b: TerrainIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.modify_terrain(b.region_ids, b.elevation_offset_m, b.elevation_scale, b.terrain))


@app.post("/api/regions", tags=["modify"], status_code=201)
def create_region(b: CustomRegionIn) -> Response:
    svc = S()
    res = svc.geo.create_custom_region(b.name, b.geometry, b.region_type, b.continent, b.population, b.elevation_mean_m, b.elevation_std_m,
                                    b.properties, b.overlap_policy)
    return committed(svc, res)


@app.post("/api/cities", tags=["modify"], status_code=201)
def add_city(b: CityIn) -> Response:
    svc = S()
    return committed(svc, {"committed": True, "region_id": svc.geo.add_city(b.name, b.lon, b.lat, b.population, b.parent_id)})


@app.delete("/api/regions/{region_id}", tags=["modify"])
def remove_region(region_id: str, include_children: bool = True) -> Response:
    svc = S()
    return committed(svc, svc.geo.remove_region(region_id, include_children))


@app.post("/api/modify/merge", tags=["modify"])
def merge(b: MergeIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.merge_regions(b.region_ids, b.name, b.new_id))


@app.post("/api/regions/{region_id}/split", tags=["modify"])
def split(region_id: str, b: SplitIn) -> Response:
    svc = S()
    return committed(svc, svc.geo.split_region(region_id, b.line, b.names))


@app.post("/api/undo", tags=["modify"])
def undo() -> Response:
    svc = S()
    return committed(svc, {"committed": svc.geo.undo()})


@app.post("/api/redo", tags=["modify"])
def redo() -> Response:
    svc = S()
    return committed(svc, {"committed": svc.geo.redo()})


@app.post("/api/reset", tags=["modify"])
def reset() -> Response:
    """Reset the world to the original Earth (the saved scenarios are not touched)."""
    return J(S().scenarios.reset_to_original())


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------
def _job(*, progress, svc: Services, **kw: Any) -> dict:
    entry, result = svc.scenarios.run_simulation(progress=progress, **kw)
    svc.remember(result)
    return {"run_id": result.run_id, "run": entry, "summary": result.summary, "warnings": result.warnings, "convergence": result.convergence}


def _timeline_job(*, progress, svc: Services, horizons, mode, modules, region_ids) -> dict:
    out = {}
    for h, r in svc.sim.run_timeline(horizons, mode, modules, progress).items():
        out[h] = {"summary": r.summary, "module_globals": r.module_globals,
                "regions": {m: {rid: v[rid] for rid in region_ids if rid in v} for m, v in r.scenario.items()} if region_ids else {}}
        svc.remember(r)
    return {"horizons": out}


@app.get("/api/simulate/modules", tags=["simulation"])
def simulation_modules() -> Response:
    return J(S(ready=False).sim.available_modules())


@app.post("/api/simulate", tags=["simulation"])
def simulate(b: SimulateIn) -> Response:
    """instant_analysis runs inline; other modes (or background=true) return 202 and a job id."""
    svc = S()
    kw = dict(scenario_id=b.scenario_id, mode=b.mode, horizon_years=b.horizon_years, modules=b.modules, keep_result=b.keep_result)
    heavy = b.mode != "instant_analysis" and cfg(svc.settings, "simulation", "heavy_task_policy", "run_in_background", default=True)
    if b.background or heavy:
        job_id = svc.sim.jobs.submit(_job, svc=svc, **kw)
        return J({"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}, 202)
    if not svc.sync_slot.acquire(blocking=False):
        raise HTTPException(429, "A simulation is already running; retry shortly or pass background=true")
    try:
        entry, result = svc.scenarios.run_simulation(**kw)
        svc.remember(result)
    finally:
        svc.sync_slot.release()
    return J({"run": entry, "result": result.to_dict()})


@app.post("/api/simulate/timeline", tags=["simulation"])
def timeline(b: TimelineIn) -> Response:
    """Results after several horizons (default 1, 10, 50, 100 years) as a background job."""
    svc = S()
    job_id = svc.sim.jobs.submit(_timeline_job, svc=svc, horizons=b.horizons, mode=b.mode, modules=b.modules, region_ids=b.region_ids)
    return J({"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}, 202)


@app.get("/api/jobs/{job_id}", tags=["simulation"])
def job_status(job_id: str, include_result: bool = True) -> Response:
    try:
        return J(S(ready=False).sim.jobs.status(job_id, include_result))
    except KeyError:
        raise HTTPException(404, f"Unknown job {job_id}") from None


@app.post("/api/jobs/{job_id}/cancel", tags=["simulation"])
def job_cancel(job_id: str) -> Response:
    return J({"cancelled": S(ready=False).sim.jobs.cancel(job_id)})


@app.get("/api/results/{run_id}", tags=["simulation"])
def get_result(run_id: str, include_baseline: bool = False, include_equilibrium: bool = False) -> Response:
    return J(S().result(run_id).to_dict(include_baseline, include_equilibrium))


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
@app.get("/api/analysis/health", tags=["analysis"])
def analysis_health() -> Response:
    return J(S(ready=False).analysis.health())


@app.get("/api/analysis/impact", tags=["analysis"])
def impact(run_id: Optional[str] = None) -> Response:
    svc = S()
    return J(svc.analysis.analyze(svc.result(run_id)))


@app.get("/api/analysis/statistics", tags=["analysis"])
def statistics(run_id: Optional[str] = None, source: Literal["delta", "scenario", "baseline"] = "delta") -> Response:
    svc = S()
    return J(svc.analysis.statistics(svc.result(run_id), source))


@app.get("/api/analysis/region/{region_id}", tags=["analysis"])
def explain_region(region_id: str, run_id: Optional[str] = None) -> Response:
    svc = S()
    return J(svc.analysis.explain_region(svc.result(run_id), region_id))


@app.post("/api/analysis/explain", tags=["analysis"])
def explain(b: ExplainIn) -> Response:
    """Natural-language explanation (Ollama when enabled, otherwise a rule-based text)."""
    svc = S()
    return J(svc.analysis.explain(svc.result(b.run_id), b.question, b.region_id, b.language))


@app.post("/api/analysis/predict-relocation", tags=["analysis"])
def predict_relocation(b: PredictIn) -> Response:
    """Instant statistical estimate for a hypothetical position (needs enough past runs to train the emulator)."""
    svc = S()
    result = svc.result(b.run_id)
    if not svc.analysis.emulator.models:
        svc.analysis.learn(result)
    if not svc.analysis.emulator.models:
        return J({"available": False, "emulator": svc.analysis.emulator.status()}, 409)
    return J(svc.analysis.predict_relocation(result, b.region_id, b.lon, b.lat))


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------
@app.get("/api/scenarios", tags=["scenarios"])
def scenario_list(tag: Optional[str] = None, q: Optional[str] = None) -> Response:
    return J(S(ready=False).scenarios.list(tag, q))


@app.get("/api/scenarios/status", tags=["scenarios"])
def scenario_status() -> Response:
    return J(S().scenarios.status())


@app.post("/api/scenarios", tags=["scenarios"], status_code=201)
def scenario_create(b: ScenarioCreateIn) -> Response:
    return J(S().scenarios.create(b.name, b.description, b.tags, b.from_current), 201)


@app.post("/api/scenarios/compare", tags=["scenarios"])
def scenario_compare(b: CompareIn) -> Response:
    return J(S().scenarios.compare(b.scenario_ids))


@app.post("/api/scenarios/import", tags=["scenarios"], status_code=201)
async def scenario_import(file: UploadFile = File(...), name: Optional[str] = None, activate: bool = False) -> Response:
    svc = S()
    data = await file.read(svc.scenarios.max_bytes + 1)
    if len(data) > svc.scenarios.max_bytes:
        raise HTTPException(413, "File is larger than the scenario size limit")
    return J(await run_in_threadpool(svc.scenarios.import_scenario, data, name, activate), 201)


@app.get("/api/scenarios/{scenario_id}", tags=["scenarios"])
def scenario_get(scenario_id: str, include_delta: bool = False) -> Response:
    return J(S(ready=False).scenarios.get(scenario_id, include_delta))


@app.put("/api/scenarios/{scenario_id}", tags=["scenarios"])
def scenario_edit(scenario_id: str, b: ScenarioMetaIn) -> Response:
    return J(S(ready=False).scenarios.edit(scenario_id, b.name, b.description, b.tags))


@app.post("/api/scenarios/{scenario_id}/save", tags=["scenarios"])
def scenario_save(scenario_id: str) -> Response:
    return J(S().scenarios.save(scenario_id))


@app.post("/api/scenarios/{scenario_id}/load", tags=["scenarios"])
def scenario_load(scenario_id: str) -> Response:
    return J(S().scenarios.load(scenario_id))


@app.post("/api/scenarios/{scenario_id}/duplicate", tags=["scenarios"], status_code=201)
def scenario_duplicate(scenario_id: str, name: Optional[str] = None) -> Response:
    return J(S(ready=False).scenarios.duplicate(scenario_id, name), 201)


@app.delete("/api/scenarios/{scenario_id}", tags=["scenarios"])
def scenario_delete(scenario_id: str) -> Response:
    return J({"deleted": S(ready=False).scenarios.delete(scenario_id)})


@app.get("/api/scenarios/{scenario_id}/history", tags=["scenarios"])
def scenario_history(scenario_id: str) -> Response:
    return J(S(ready=False).scenarios.history(scenario_id))


@app.get("/api/scenarios/{scenario_id}/export", tags=["scenarios"])
def scenario_export(scenario_id: str, fmt: Literal["json", "geojson", "csv"] = "json") -> Response:
    name, data, media = S().scenarios.export_scenario(scenario_id, fmt)
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/scenarios/{scenario_id}/results/export", tags=["scenarios"])
def scenario_results_export(scenario_id: str, run_id: Optional[str] = None, fmt: Literal["json", "csv"] = "json") -> Response:
    name, data, media = S().scenarios.export_results(scenario_id, run_id, fmt)
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


# --------------------------------------------------------------------------------------
# Frontend (mounted last so that /api/* always wins)
# --------------------------------------------------------------------------------------
_frontend = Path(os.getenv("FRONTEND_DIR", "frontend"))
if _frontend.is_dir():
    app.mount("/", StaticFiles(directory=_frontend, html=True), name="frontend")
else:
    logger.warning("Frontend folder '%s' not found: only the API is served", _frontend)


if __name__ == "__main__":  # python -m backend.main
    import uvicorn

    uvicorn.run("backend.main:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")),
                reload=os.getenv("APP_ENV", "development") == "development")