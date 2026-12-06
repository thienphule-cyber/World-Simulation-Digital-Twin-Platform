"""
scenarios.py - Scenario management: create, save, load, edit, duplicate, delete, compare, import/export.

A scenario stores only the DIFFERENCE from the original Earth (changed regions, moved rivers/lakes, the
transformation history), as JSON. Loading re-applies that difference to the freshly loaded original data,
so files stay small and never duplicate the online datasets.

* Storage: local JSON files (development) or any S3-compatible object storage (Render needs this, because
its free-tier filesystem is temporary). Writes are atomic; a small index file makes listing cheap.
* Simulation history: every run started through the manager is recorded (summary + compressed full result),
and flagged "stale" when the scenario was modified after the run.
* Compare: geographic differences between scenarios plus the impact comparison of AnalysisEngine.
* Exchange formats: JSON (scenario file, re-importable), GeoJSON (full modified world) and CSV (changes).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import uuid
from dataclasses import fields
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from shapely.geometry import mapping, shape

try:  # works both as `backend.scenarios` and as a top-level module
    from .geographic import PARENTED_LAYERS, GeographicEngine, cfg, haversine_km, jsonable, utc_now
    from .simulation import SimulationEngine, SimulationResult
except ImportError:  # pragma: no cover
    from geographic import PARENTED_LAYERS, GeographicEngine, cfg, haversine_km, jsonable, utc_now
    from simulation import SimulationEngine, SimulationResult

logger = logging.getLogger("world_simulator.scenarios")

SCHEMA_KIND = "world_simulator_scenario"
INDEX_KEY = "scenarios/index.json"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_IMPORT_FEATURES = 5000
MAX_HISTORY = 50                       # simulation runs kept per scenario
_SCALARS = ("name", "region_type", "parent_id", "continent", "population", "elevation_mean_m", "elevation_std_m", "terrain")


class ScenarioError(Exception):
    pass


class ScenarioNotFound(ScenarioError):
    pass


class ScenarioLimitError(ScenarioError):
    pass


class ScenarioFormatError(ScenarioError):
    pass


# --------------------------------------------------------------------------------------
# Storage backends
# --------------------------------------------------------------------------------------
class StorageBackend:
    persistent = True

    def put(self, key: str, data: bytes) -> None:
        raise NotImplementedError

    def get(self, key: str) -> bytes:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError

    def list(self, prefix: str = "") -> list[str]:
        raise NotImplementedError


class LocalStorage(StorageBackend):
    """JSON files in a folder. NOT persistent on hosts with a temporary filesystem (e.g. Render free tier)."""
    persistent = False

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents:
            raise ScenarioError(f"Invalid storage key: {key}")
        return p

    def put(self, key: str, data: bytes) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)                      # atomic: readers never see a half-written file

    def get(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError as exc:
            raise KeyError(key) from exc

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def list(self, prefix: str = "") -> list[str]:
        keys = (str(f.relative_to(self.root)).replace(os.sep, "/") for f in self.root.rglob("*") if f.is_file() and not f.name.endswith(".tmp"))
        return sorted(k for k in keys if k.startswith(prefix))


class ObjectStorage(StorageBackend):
    """S3-compatible storage (Cloudflare R2, Backblaze B2, AWS S3, MinIO...). Needs `pip install boto3`."""

    def __init__(self, conf: dict):
        try:
            import boto3
        except ImportError as exc:
            raise ScenarioError("Object storage needs boto3: pip install boto3") from exc
        env = lambda name: os.getenv(conf.get(name, ""), "") if conf.get(name) else ""
        self.bucket = env("bucket_env")
        if not self.bucket:
            raise ScenarioError("Object storage bucket is not configured (see OBJECT_STORAGE_* in .env)")
        self.s3 = boto3.client("s3", endpoint_url=env("endpoint_url_env") or None, aws_access_key_id=env("access_key_env") or None,
                            aws_secret_access_key=env("secret_key_env") or None, region_name=env("region_env") or "auto")

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.s3.exceptions.NoSuchKey as exc:
            raise KeyError(key) from exc

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=key)

    def list(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            keys += [o["Key"] for o in page.get("Contents", [])]
        return sorted(keys)


def make_storage(settings: dict) -> StorageBackend:
    """Backend chosen by settings.scenarios.storage_backend (local_json | object_storage); never falls back silently."""
    if cfg(settings, "scenarios", "storage_backend", default="local_json") == "object_storage":
        return ObjectStorage(cfg(settings, "scenarios", "object_storage", default={}))
    return LocalStorage(cfg(settings, "scenarios", "local_dir", default="scenarios_data"))


# --------------------------------------------------------------------------------------
# Delta between the current world and the original Earth
# --------------------------------------------------------------------------------------
def _same(a: Any, b: Any) -> bool:
    na = a is None or (isinstance(a, float) and math.isnan(a))
    nb = b is None or (isinstance(b, float) and math.isnan(b))
    if na or nb:
        return na and nb
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def _unchanged(a, b) -> bool:
    return (a.geometry.equals_exact(b.geometry, 1e-9) and all(_same(a[k], b[k]) for k in _SCALARS)
            and jsonable(a["properties"] or {}) == jsonable(b["properties"] or {}))


def _layer_fc(gdf) -> list[dict]:
    return [{"type": "Feature", "id": r["feature_id"], "properties": jsonable({"name": r["name"], "parent_id": r["parent_id"], **(r["properties"] or {})}),
            "geometry": jsonable(mapping(r.geometry))} for _, r in gdf.iterrows() if not r.geometry.is_empty]


def build_delta(geo: GeographicEngine) -> dict:
    """Everything that differs from the original Earth. Fully erased regions are stored as removed."""
    with geo._lock:
        cur, org = geo.regions, geo.original
        modified, removed = [], [r for r in org.index if r not in cur.index]
        for rid in cur.index:
            if cur.at[rid, "geometry"].is_empty:
                if rid in org.index:
                    removed.append(rid)
            elif rid not in org.index or not _unchanged(cur.loc[rid], org.loc[rid]):
                modified.append(rid)
        layers: dict[str, dict] = {}
        for name in PARENTED_LAYERS:
            now, was = geo.layers.get(name), geo.original_layers.get(name)
            if now is None or was is None:
                continue
            old = {f["id"]: f for f in _layer_fc(was)}
            new = {f["id"]: f for f in _layer_fc(now)}
            changed = [f for i, f in new.items() if i not in old or f != old[i]]
            gone = [i for i in old if i not in new]
            if changed or gone:
                layers[name] = {"modified": changed, "removed": gone}
        fc = geo.to_geojson(modified)
        for f in fc["features"]:
            f["properties"]["climate"] = None        # derived by the simulation; must not make a scenario look modified
        return jsonable({"modified": fc, "removed": sorted(set(removed)), "layers": layers,
                        "history": geo.get_history(), "accepted_overlaps": [list(k) for k in geo._accepted_overlaps]})


def delta_hash(delta: dict) -> str:
    return hashlib.sha256(json.dumps(delta, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def merged_state(geo: GeographicEngine, delta: dict) -> dict:
    """Original Earth + delta as a full export_state()-style dict (does not touch the engine's current world)."""
    geo.ensure_loaded()
    feats = {f["id"]: f for f in geo.to_geojson(original=True)["features"]}
    for rid in delta.get("removed", []):
        feats.pop(rid, None)
    for f in delta.get("modified", {}).get("features", []):
        feats[f["id"]] = f
    layers = {}
    for name, was in geo.original_layers.items():
        if name not in PARENTED_LAYERS:
            continue
        lf = {f["id"]: f for f in _layer_fc(was)}
        d = delta.get("layers", {}).get(name, {})
        for i in d.get("removed", []):
            lf.pop(i, None)
        for f in d.get("modified", []):
            lf[f["id"]] = f
        layers[name] = {"type": "FeatureCollection", "features": list(lf.values())}
    return {"regions": {"type": "FeatureCollection", "features": list(feats.values())}, "layers": layers,
            "history": delta.get("history", []), "accepted_overlaps": delta.get("accepted_overlaps", [])}


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:60] or "scenario"


# --------------------------------------------------------------------------------------
# Scenario manager
# --------------------------------------------------------------------------------------
class ScenarioManager:
    """Scenario CRUD, simulation history, comparison and file exchange on top of the shared engines."""

    def __init__(self, geo: GeographicEngine, sim: Optional[SimulationEngine] = None, analysis: Any = None,
                settings: Optional[dict] = None, storage: Optional[StorageBackend] = None):
        self.geo, self.sim, self.analysis = geo, sim, analysis
        self.settings = settings if settings is not None else geo.settings
        self.store = storage or make_storage(self.settings)
        self.schema_version = int(cfg(self.settings, "scenarios", "schema_version", default=1))
        self.max_scenarios = int(cfg(self.settings, "scenarios", "max_scenarios", default=100))
        self.max_bytes = int(float(cfg(self.settings, "scenarios", "max_scenario_size_mb", default=20)) * 1e6)
        self.autosave = bool(cfg(self.settings, "scenarios", "autosave", default=True))
        self.max_compare = int(cfg(self.settings, "limits", "max_compare_scenarios", default=4))
        self.active_id: Optional[str] = None
        self._saved_hash: Optional[str] = None
        self._lock = threading.RLock()
        self._index: Optional[dict[str, dict]] = None

    # ---- documents and index
    @staticmethod
    def _check_id(sid: str) -> str:
        if not isinstance(sid, str) or not ID_RE.match(sid):
            raise ScenarioError("Invalid scenario id")
        return sid

    def _key(self, sid: str) -> str:
        return f"scenarios/{self._check_id(sid)}.json"

    def _read_doc(self, sid: str) -> dict:
        try:
            doc = json.loads(self.store.get(self._key(sid)))
        except KeyError as exc:
            raise ScenarioNotFound(f"Scenario '{sid}' does not exist") from exc
        if doc.get("schema_version", 1) > self.schema_version:
            raise ScenarioFormatError(f"Scenario schema {doc['schema_version']} is newer than this server ({self.schema_version})")
        return doc

    def _meta(self, doc: dict, size: int) -> dict:
        d = doc.get("delta", {})
        return {"scenario_id": doc["scenario_id"], "name": doc["name"], "description": doc.get("description", ""), "tags": doc.get("tags", []),
                "created_at": doc["created_at"], "updated_at": doc["updated_at"], "parent_id": doc.get("parent_id"),
                "changed_regions": len(d.get("modified", {}).get("features", [])), "removed_regions": len(d.get("removed", [])),
                "history_operations": len(d.get("history", [])), "simulations": len(doc.get("simulations", [])),
                "delta_hash": doc.get("delta_hash"), "size_bytes": size}

    def _load_index(self) -> dict[str, dict]:
        if self._index is None:
            try:
                self._index = json.loads(self.store.get(INDEX_KEY))
            except (KeyError, ValueError):
                self._index = {}
                for key in self.store.list("scenarios/"):
                    if key.endswith(".json") and not key.endswith("index.json"):
                        raw = self.store.get(key)
                        doc = json.loads(raw)
                        self._index[doc["scenario_id"]] = self._meta(doc, len(raw))
        return self._index

    def _write_doc(self, doc: dict) -> dict:
        data = json.dumps(jsonable(doc), separators=(",", ":")).encode()
        if len(data) > self.max_bytes:
            raise ScenarioLimitError(f"Scenario is {len(data) / 1e6:.1f} MB; the limit is {self.max_bytes / 1e6:.0f} MB")
        with self._lock:
            idx = self._load_index()
            if doc["scenario_id"] not in idx and len(idx) >= self.max_scenarios:
                raise ScenarioLimitError(f"Maximum of {self.max_scenarios} scenarios reached")
            self.store.put(self._key(doc["scenario_id"]), data)
            idx[doc["scenario_id"]] = self._meta(doc, len(data))
            self.store.put(INDEX_KEY, json.dumps(idx).encode())
            return idx[doc["scenario_id"]]

    def _new_doc(self, name: str, description: str, tags: Optional[Sequence[str]], delta: dict, parent_id: Optional[str] = None) -> dict:
        now = utc_now()
        return {"schema_version": self.schema_version, "kind": SCHEMA_KIND, "scenario_id": "sc_" + uuid.uuid4().hex[:12],
                "name": (name or "Untitled scenario").strip()[:120], "description": description[:2000], "tags": [str(t)[:40] for t in (tags or [])][:20],
                "created_at": now, "updated_at": now, "parent_id": parent_id, "delta": delta, "delta_hash": delta_hash(delta), "simulations": []}

    # ---- lifecycle
    def create(self, name: str, description: str = "", tags: Optional[Sequence[str]] = None, from_current: bool = False) -> dict:
        """New scenario. By default it starts from the original Earth; from_current=True keeps the present world."""
        with self._lock:
            self.geo.ensure_loaded()
            if not from_current:
                self.geo.reset_to_original()
            doc = self._new_doc(name, description, tags, build_delta(self.geo))
            meta = self._write_doc(doc)
            self.active_id, self._saved_hash = doc["scenario_id"], doc["delta_hash"]
            return meta

    def save(self, scenario_id: Optional[str] = None, name: Optional[str] = None, description: Optional[str] = None,
            tags: Optional[Sequence[str]] = None) -> dict:
        """Save the current world into a scenario (default: the active one). Creates it if there is none."""
        with self._lock:
            sid = scenario_id or self.active_id
            if sid is None:
                return self.create(name or "Untitled scenario", description or "", tags, from_current=True)
            doc = self._read_doc(sid)
            doc["delta"] = build_delta(self.geo)
            doc["delta_hash"] = delta_hash(doc["delta"])
            doc["updated_at"] = utc_now()
            for key, val in (("name", name), ("description", description), ("tags", tags)):
                if val is not None:
                    doc[key] = val if key == "tags" else str(val)
            meta = self._write_doc(doc)
            self.active_id, self._saved_hash = sid, doc["delta_hash"]
            return meta

    def load(self, scenario_id: str) -> dict:
        """Apply a scenario to the shared world state and make it the active one."""
        with self._lock:
            doc = self._read_doc(scenario_id)
            applied = self.geo.import_state(merged_state(self.geo, doc["delta"]))
            self.active_id, self._saved_hash = scenario_id, doc["delta_hash"]
            report = self.geo.validate_for_simulation()
            return {"scenario": self._meta(doc, 0), "applied": applied, "valid_for_simulation": report.ok, "validation_errors": [i.message for i in report.errors[:5]]}

    def edit(self, scenario_id: str, name: Optional[str] = None, description: Optional[str] = None, tags: Optional[Sequence[str]] = None) -> dict:
        """Edit metadata only. To edit the geography, load the scenario, modify the world and save()."""
        with self._lock:
            doc = self._read_doc(scenario_id)
            if name is not None:
                doc["name"] = name.strip()[:120]
            if description is not None:
                doc["description"] = description[:2000]
            if tags is not None:
                doc["tags"] = [str(t)[:40] for t in tags][:20]
            doc["updated_at"] = utc_now()
            return self._write_doc(doc)

    def duplicate(self, scenario_id: str, new_name: Optional[str] = None) -> dict:
        """Copy a scenario's world (not its simulation history) under a new id."""
        with self._lock:
            src = self._read_doc(scenario_id)
            doc = self._new_doc(new_name or f"{src['name']} (copy)", src.get("description", ""), src.get("tags"), src["delta"], parent_id=scenario_id)
            return self._write_doc(doc)

    def delete(self, scenario_id: str) -> bool:
        with self._lock:
            self._read_doc(scenario_id)
            for key in self.store.list(f"results/{scenario_id}/"):
                self.store.delete(key)
            self.store.delete(self._key(scenario_id))
            idx = self._load_index()
            idx.pop(scenario_id, None)
            self.store.put(INDEX_KEY, json.dumps(idx).encode())
            if self.active_id == scenario_id:
                self.active_id = self._saved_hash = None
            return True

    def reset_to_original(self) -> dict:
        """Back to the unmodified Earth (the active scenario is detached, not deleted)."""
        with self._lock:
            self.geo.reset_to_original()
            self.active_id = self._saved_hash = None
            return {"reset": True}

    def list(self, tag: Optional[str] = None, query: Optional[str] = None) -> list[dict]:
        rows = list(self._load_index().values())
        if tag:
            rows = [r for r in rows if tag in r.get("tags", [])]
        if query:
            rows = [r for r in rows if query.lower() in (r["name"] + " " + r.get("description", "")).lower()]
        return sorted(rows, key=lambda r: r["updated_at"], reverse=True)

    def get(self, scenario_id: str, include_delta: bool = False) -> dict:
        doc = self._read_doc(scenario_id)
        out = {**self._meta(doc, 0), "history": self.history(scenario_id), "persistent_storage": self.store.persistent}
        if include_delta:
            out["delta"] = doc["delta"]
        return out

    def is_dirty(self) -> bool:
        """True if the current world differs from what was last saved or loaded."""
        if self.active_id is None:
            return bool(self.geo.history)
        return delta_hash(build_delta(self.geo)) != self._saved_hash

    def status(self) -> dict:
        return {"active_scenario": self.active_id, "dirty": self.is_dirty() if self.geo.loaded else False, "storage": type(self.store).__name__,
                "persistent_storage": self.store.persistent, "scenarios": len(self._load_index()), "max_scenarios": self.max_scenarios}

    def maybe_autosave(self) -> bool:
        """Call after a modification: saves the active scenario when autosave is on and something changed."""
        if self.autosave and self.active_id and self.geo.loaded and delta_hash(build_delta(self.geo)) != self._saved_hash:
            self.save()
            return True
        return False

    # ---- simulation history
    def history(self, scenario_id: str) -> list[dict]:
        doc = self._read_doc(scenario_id)
        return [{**s, "stale": s.get("state_hash") != doc["delta_hash"]} for s in doc.get("simulations", [])]

    def _record_run(self, scenario_id: str, result: SimulationResult, keep_result: bool) -> dict:
        with self._lock:
            doc = self._read_doc(scenario_id)
            entry = {"run_id": result.run_id, "created_at": result.created_at, "mode": result.mode, "horizon_years": result.horizon_years,
                    "modules": result.modules, "runtime_s": result.runtime_s, "converged": result.convergence.get("converged"),
                    "warnings": result.warnings[:5], "state_hash": delta_hash(build_delta(self.geo)), "result_key": None}
            if self.analysis is not None:
                try:
                    overall = self.analysis.analyze(result)["overall"]
                    entry["overall"] = {k: overall[k] for k in ("level", "direction", "severity")}
                except Exception as exc:  # analysis must never break a finished run
                    logger.warning("Impact analysis skipped: %s", exc)
            if keep_result:
                key = f"results/{scenario_id}/{result.run_id}.json.gz"
                self.store.put(key, gzip.compress(json.dumps(result.to_dict(include_baseline=True, include_equilibrium=True)).encode()))
                entry["result_key"] = key
            doc["simulations"] = (doc.get("simulations", []) + [entry])[-MAX_HISTORY:]
            keep = {s["result_key"] for s in doc["simulations"] if s.get("result_key")}
            for key in self.store.list(f"results/{scenario_id}/"):
                if key not in keep:
                    self.store.delete(key)
            self._write_doc(doc)
            return entry

    def run_simulation(self, scenario_id: Optional[str] = None, mode: str = "instant_analysis", horizon_years: Optional[float] = None,
                    modules: Optional[Sequence[str]] = None, background: bool = False, keep_result: bool = True, progress: Any = None):
        """
        Run the simulation on a scenario (loaded first if it is not the active one) and record it in its history.
        Returns (history_entry_or_None, SimulationResult); with background=True returns a job id instead.
        """
        if self.sim is None:
            raise ScenarioError("ScenarioManager was created without a SimulationEngine")
        if background:
            return self.sim.jobs.submit(lambda progress, **kw: self._run_job(progress=progress, **kw), scenario_id=scenario_id, mode=mode,
                                        horizon_years=horizon_years, modules=modules, keep_result=keep_result)
        with self._lock:
            if scenario_id and scenario_id != self.active_id:
                self.load(scenario_id)
            sid = scenario_id or self.active_id
            result = self.sim.run(mode=mode, modules=modules, horizon_years=horizon_years, progress=progress)
            return (self._record_run(sid, result, keep_result) if sid else None), result

    def _run_job(self, progress: Any, **kw: Any) -> dict:
        entry, result = self.run_simulation(progress=progress, **kw)
        return jsonable({"scenario_id": kw.get("scenario_id") or self.active_id, "run": entry, "summary": result.summary, "warnings": result.warnings})

    def get_result(self, scenario_id: str, run_id: Optional[str] = None) -> SimulationResult:
        """Stored result of a run (default: the latest one that kept its result)."""
        runs = [s for s in self._read_doc(scenario_id).get("simulations", []) if s.get("result_key")]
        if run_id:
            runs = [s for s in runs if s["run_id"] == run_id]
        if not runs:
            raise ScenarioNotFound("No stored simulation result for this scenario (run a simulation first)")
        data = json.loads(gzip.decompress(self.store.get(runs[-1]["result_key"])))
        return SimulationResult(**{f.name: data[f.name] for f in fields(SimulationResult)})

    # ---- comparison
    def compare(self, scenario_ids: Sequence[str]) -> dict:
        """Geographic differences between scenarios and (when results exist) the impact comparison."""
        ids = list(dict.fromkeys(scenario_ids))
        if not 2 <= len(ids) <= self.max_compare:
            raise ScenarioLimitError(f"Compare between 2 and {self.max_compare} scenarios")
        docs = {sid: self._read_doc(sid) for sid in ids}
        label = {}
        for sid, d in docs.items():
            label[sid] = d["name"] if d["name"] not in label.values() else f"{d['name']} [{sid[-4:]}]"
        changed = {sid: {f["id"]: f["properties"] for f in d["delta"]["modified"]["features"]} for sid, d in docs.items()}
        shared = set.intersection(*(set(c) for c in changed.values()))
        diffs = []
        for rid in shared:
            pts = [(c[rid].get("centroid_lon"), c[rid].get("centroid_lat")) for c in changed.values() if c[rid].get("centroid_lon") is not None]
            far = max((float(haversine_km(a[0], a[1], np.array([b[0]]), np.array([b[1]]))[0]) for i, a in enumerate(pts) for b in pts[i + 1:]), default=0.0)
            if far > 1.0:
                diffs.append({"region_id": rid, "name": next(iter(changed.values()))[rid].get("name"), "max_position_difference_km": far})
        out: dict[str, Any] = {
            "scenarios": [{"scenario_id": sid, "name": label[sid], "changed_regions": len(changed[sid]), "removed_regions": len(docs[sid]["delta"]["removed"]),
                        "transformations": len(docs[sid]["delta"]["history"])} for sid in ids],
            "regions_changed_in_all": len(shared), "regions_changed_only_in_one": sum(1 for r in set().union(*changed.values()) if sum(r in c for c in changed.values()) == 1),
            "largest_position_differences": sorted(diffs, key=lambda x: -x["max_position_difference_km"])[:10]}
        results, missing = {}, []
        for sid in ids:
            try:
                results[label[sid]] = self.get_result(sid)
            except ScenarioNotFound:
                missing.append(label[sid])
        out["missing_results"] = missing
        if self.analysis is not None and len(results) >= 2:
            out["impact_comparison"] = self.analysis.compare(results)
        elif len(results) < 2:
            out["note"] = "Run a simulation for at least two of the scenarios to get an impact comparison."
        out["stale_results"] = [label[sid] for sid in ids if any(s["stale"] for s in self.history(sid))]
        return jsonable(out)

    # ---- import / export
    def _changes_table(self, doc: dict) -> pd.DataFrame:
        rows = []
        for f in doc["delta"]["modified"]["features"]:
            p = f["properties"]
            before = self.geo.original.loc[f["id"]] if f["id"] in self.geo.original.index else None
            b_lon, b_lat, b_area = (before["centroid_lon"], before["centroid_lat"], before["area_km2"]) if before is not None else (None, None, None)
            shift = float(haversine_km(b_lon, b_lat, np.array([p["centroid_lon"]]), np.array([p["centroid_lat"]]))[0]) if before is not None and p.get("centroid_lon") is not None and not pd.isna(b_lon) else None
            rows.append({"region_id": f["id"], "name": p.get("name"), "region_type": p.get("region_type"), "status": "modified" if before is not None else "added",
                        "lon_before": b_lon, "lat_before": b_lat, "lon_after": p.get("centroid_lon"), "lat_after": p.get("centroid_lat"), "shift_km": shift,
                        "area_km2_before": b_area, "area_km2_after": p.get("area_km2"),
                         "area_change_pct": (p["area_km2"] / b_area - 1) * 100 if b_area and p.get("area_km2") is not None else None, "population": p.get("population")})
        rows += [{"region_id": r, "status": "removed"} for r in doc["delta"]["removed"]]
        return pd.DataFrame(rows)

    def export_scenario(self, scenario_id: str, fmt: str = "json") -> tuple[str, bytes, str]:
        """Returns (filename, bytes, media_type). fmt: json (re-importable), geojson (full modified world) or csv (changes)."""
        allowed = cfg(self.settings, "scenarios", "export_formats", default=["json", "geojson", "csv"])
        if fmt not in allowed:
            raise ScenarioFormatError(f"Format must be one of {allowed}")
        doc = self._read_doc(scenario_id)
        base = _safe_name(doc["name"])
        if fmt == "json":
            keep = {k: v for k, v in doc.items() if k != "simulations"}          # results are exported separately
            return f"{base}.scenario.json", json.dumps(keep, indent=1).encode(), "application/json"
        if fmt == "geojson":
            return f"{base}.geojson", json.dumps(merged_state(self.geo, doc["delta"])["regions"]).encode(), "application/geo+json"
        return f"{base}_changes.csv", self._changes_table(doc).to_csv(index=False).encode(), "text/csv"

    def export_results(self, scenario_id: str, run_id: Optional[str] = None, fmt: str = "json") -> tuple[str, bytes, str]:
        """Export a stored simulation result: json (summary + deltas) or csv (one row per region, module.metric columns)."""
        result = self.get_result(scenario_id, run_id)
        base = f"{_safe_name(self._read_doc(scenario_id)['name'])}_{result.run_id}"
        if fmt == "json":
            return f"{base}.json", json.dumps(result.to_dict()).encode(), "application/json"
        if fmt != "csv":
            raise ScenarioFormatError("Result format must be json or csv")
        cols: dict[str, dict] = {}
        for mod, regions in result.delta.items():
            for rid, d in regions.items():
                for k, v in d.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        cols.setdefault(f"{mod}.{k}", {})[rid] = v
        buf = io.StringIO()
        pd.DataFrame(cols).rename_axis("region_id").to_csv(buf)
        return f"{base}_deltas.csv", buf.getvalue().encode(), "text/csv"

    def import_scenario(self, data: bytes | str | dict, name: Optional[str] = None, activate: bool = False) -> dict:
        """Import a scenario file (as produced by export_scenario('json')). It always gets a new id."""
        if isinstance(data, (bytes, str)):
            if len(data) > self.max_bytes:
                raise ScenarioLimitError("File is larger than the scenario size limit")
            try:
                data = json.loads(data)
            except ValueError as exc:
                raise ScenarioFormatError("File is not valid JSON") from exc
        doc = self._validate_import(data)
        new = self._new_doc(name or doc["name"], doc.get("description", ""), doc.get("tags"), doc["delta"])
        new["imported_from"] = doc.get("scenario_id")
        meta = self._write_doc(new)
        if activate:
            return {**self.load(new["scenario_id"]), "scenario": meta}
        return meta

    def _validate_import(self, doc: Any) -> dict:
        """Structural and geometric checks so a bad or hostile file cannot corrupt the world state."""
        if not isinstance(doc, dict) or doc.get("kind") != SCHEMA_KIND:
            raise ScenarioFormatError("Not a World Simulator scenario file")
        if int(doc.get("schema_version", 0)) > self.schema_version:
            raise ScenarioFormatError("Scenario was created by a newer version of World Simulator")
        delta = doc.get("delta")
        if not isinstance(delta, dict) or not isinstance(delta.get("modified", {}).get("features"), list):
            raise ScenarioFormatError("Scenario has no valid 'delta.modified' section")
        feats = delta["modified"]["features"]
        if len(feats) > MAX_IMPORT_FEATURES:
            raise ScenarioLimitError(f"More than {MAX_IMPORT_FEATURES} regions")
        for f in feats:
            if not isinstance(f.get("id"), str) or not isinstance(f.get("properties"), dict) or not f.get("geometry"):
                raise ScenarioFormatError(f"Malformed region feature: {str(f.get('id'))[:40]}")
            if f["properties"].get("region_type") not in ("country", "city", "continent", "custom"):
                raise ScenarioFormatError(f"Unknown region_type in {f['id']}")
            try:
                self.geo._check_coordinates(shape(f["geometry"]))
            except Exception as exc:
                raise ScenarioFormatError(f"Invalid geometry in {f['id']}: {exc}") from exc
        if not all(isinstance(r, str) for r in delta.get("removed", [])):
            raise ScenarioFormatError("'delta.removed' must be a list of region ids")
        delta.setdefault("removed", [])
        delta.setdefault("layers", {})
        delta.setdefault("history", [])
        delta.setdefault("accepted_overlaps", [])
        return doc