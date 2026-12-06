"""
analysis.py - Impact analysis, statistics, scenario comparison and AI-assisted interpretation.

* Impact analysis: aggregates simulation deltas into six categories (climate, environment, population,
economy, infrastructure, geopolitics) with severity, direction, most-affected regions, dependency
analysis (correlations along the module chain) and an uncertainty report.
* Statistics and scenario comparison over SimulationResult objects.
* Machine learning (scikit-learn): clusters regions by impact profile, flags anomalies and trains a
scenario emulator from past runs so that "what if region X moved there?" can be answered instantly.
* LLM (Ollama): explains results in natural language from a compact fact sheet. Numbers in the answer are
checked against the facts; if Ollama is off or unreachable a rule-based narrative is returned instead.

AI supports the scientific models, it never replaces them: the LLM never computes numbers.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import httpx
import numpy as np
import pandas as pd

try:  # works both as `backend.analysis` and as a top-level module
    from .geographic import haversine_km, jsonable
except ImportError:  # pragma: no cover
    from geographic import haversine_km, jsonable

try:  # scikit-learn is optional: without it the ML features report "unavailable"
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest, RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    HAVE_SKLEARN = False

logger = logging.getLogger("world_simulator.analysis")

MODULE_ORDER = ["climate", "ocean", "hydrology", "geology", "ecosystem", "population", "infrastructure", "economy", "geopolitics"]
CATEGORY_MODULES = {"climate": ["climate"], "environment": ["ecosystem", "hydrology", "geology"], "population": ["population"],
                    "economy": ["economy"], "infrastructure": ["infrastructure"], "geopolitics": ["geopolitics"]}

# (category, module, metric, aggregation, good, scale, label)
#   aggregation: mean = weighted mean of regional deltas; sum = world total, judged as % of the baseline total
#   good: +1 higher is better, -1 lower is better, 0 neutral;  scale: change regarded as "large" (units, or % for sums)
IMPACT_DEFS = [
    ("climate", "climate", "temperature_c", "mean", 0, 3.0, "mean temperature (C)"),
    ("climate", "climate", "precipitation_mm", "mean", 0, 200.0, "precipitation (mm/yr)"),
    ("climate", "climate", "heat_extreme_index", "mean", -1, 0.2, "heat extremes index"),
    ("climate", "climate", "drought_risk_index", "mean", -1, 0.2, "drought risk index"),
    ("climate", "climate", "flood_risk_index", "mean", -1, 0.2, "flood risk index"),
    ("environment", "ecosystem", "biodiversity_index", "mean", 1, 10.0, "biodiversity index"),
    ("environment", "ecosystem", "extinction_risk_index", "mean", -1, 0.2, "extinction risk index"),
    ("environment", "ecosystem", "vegetation_cover", "mean", 1, 0.15, "vegetation cover"),
    ("environment", "ecosystem", "agricultural_suitability", "mean", 1, 0.15, "agricultural suitability"),
    ("environment", "hydrology", "runoff_mm", "mean", 1, 80.0, "runoff (mm/yr)"),
    ("environment", "geology", "erosion_risk_index", "mean", -1, 0.1, "erosion risk index"),
    ("population", "population", "habitability_index", "mean", 1, 0.1, "habitability index"),
    ("population", "population", "population_equilibrium", "sum", 1, 5.0, "equilibrium population (%)"),
    ("population", "population", "displaced_people", "sum", -1, 5e7, "displaced people"),
    ("economy", "economy", "gdp_musd", "sum", 1, 3.0, "world GDP (%)"),
    ("economy", "economy", "gdp_per_capita_usd", "mean", 1, 1000.0, "GDP per capita (USD)"),
    ("economy", "economy", "food_per_capita_ratio", "mean", 1, 0.15, "food per capita ratio"),
    ("economy", "economy", "trade_openness", "mean", 1, 0.05, "trade openness"),
    ("infrastructure", "infrastructure", "living_conditions_index", "mean", 1, 0.05, "living conditions index"),
    ("infrastructure", "infrastructure", "infrastructure_risk_index", "mean", -1, 0.05, "infrastructure risk index"),
    ("infrastructure", "infrastructure", "connectivity_index", "mean", 1, 0.05, "connectivity index"),
    ("infrastructure", "infrastructure", "energy_demand_twh", "sum", 0, 5.0, "energy demand (%)"),
    ("geopolitics", "geopolitics", "tension_index", "mean", -1, 0.05, "border tension index"),
    ("geopolitics", "geopolitics", "border_length_km", "sum", 0, 5.0, "total border length (%)"),
]
DEP_METRICS = ["climate.temperature_c", "climate.precipitation_mm", "hydrology.runoff_mm", "ecosystem.agricultural_suitability",
            "ecosystem.biodiversity_index", "population.habitability_index", "infrastructure.living_conditions_index",
            "economy.gdp_per_capita_usd", "geopolitics.tension_index"]
FEATURE_WORDS = {"climate.temperature_c": ("warmer", "cooler"), "climate.precipitation_mm": ("wetter", "drier"),
                "hydrology.runoff_mm": ("more runoff", "less runoff"), "ecosystem.agricultural_suitability": ("better farmland", "worse farmland"),
                "ecosystem.biodiversity_index": ("more biodiversity", "less biodiversity"), "population.habitability_index": ("more habitable", "less habitable"),
                "infrastructure.living_conditions_index": ("better living conditions", "worse living conditions"),
                "economy.gdp_per_capita_usd": ("richer", "poorer"), "geopolitics.tension_index": ("more tension", "less tension")}
LEVELS = [(0.1, "negligible"), (0.3, "minor"), (0.6, "moderate"), (9.9, "severe")]
TEXT = {
    "en": {"overall": "Overall impact: {level} ({direction}).", "cats": "Strongest changes: {items}.", "regions": "Most affected regions: {items}.",
        "links": "Cross-region relations: {items}.", "conf": "Confidence: {conf}.", "caveat": "These are idealised model estimates, not forecasts.",
        "level": {"negligible": "negligible", "minor": "minor", "moderate": "moderate", "severe": "severe"},
        "direction": {"positive": "net positive", "negative": "net negative", "mixed": "mixed", "neutral": "neutral"},
        "cat": {"climate": "climate", "environment": "environment", "population": "population", "economy": "economy",
                "infrastructure": "infrastructure", "geopolitics": "geopolitics"}},
    "vi": {"overall": "Tác động tổng thể: {level} ({direction}).", "cats": "Thay đổi lớn nhất: {items}.", "regions": "Khu vực bị ảnh hưởng nhiều nhất: {items}.",
        "links": "Quan hệ giữa các yếu tố: {items}.", "conf": "Độ tin cậy: {conf}.", "caveat": "Đây là ước lượng của mô hình đơn giản hóa, không phải dự báo.",
        "level": {"negligible": "không đáng kể", "minor": "nhẹ", "moderate": "trung bình", "severe": "nghiêm trọng"},
        "direction": {"positive": "tích cực", "negative": "tiêu cực", "mixed": "trái chiều", "neutral": "trung tính"},
        "cat": {"climate": "khí hậu", "environment": "môi trường", "population": "dân số", "economy": "kinh tế",
                "infrastructure": "hạ tầng", "geopolitics": "địa chính trị"}},
}


def _level(severity: float) -> str:
    return next(name for limit, name in LEVELS if severity < limit)


def _fmt(x: float) -> str:
    a = abs(x)
    return f"{x / 1e9:+.2f}B" if a >= 1e9 else f"{x / 1e6:+.1f}M" if a >= 1e6 else f"{x / 1e3:+.1f}k" if a >= 1e4 else f"{x:+.3g}"


def _sig(x: Any, digits: int = 3) -> Any:
    """Round floats to a few significant digits (keeps prompts short and numbers easy to verify)."""
    if isinstance(x, float):
        return 0.0 if x == 0 or not math.isfinite(x) else round(x, digits - 1 - int(math.floor(math.log10(abs(x)))))
    if isinstance(x, dict):
        return {k: _sig(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sig(v, digits) for v in x]
    return x


# --------------------------------------------------------------------------------------
# Configuration and the Ollama client
# --------------------------------------------------------------------------------------
def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class AnalysisConfig:
    ai_enabled: bool = False          # master switch for ML + LLM features
    ollama_enabled: bool = False      # use the LLM for narratives
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2"
    timeout: float = 120.0
    temperature: float = 0.2
    num_ctx: int = 8192
    keep_alive: str = "10m"
    api_key: str = ""
    language: str = "vi"
    seed: int = 42
    cache_size: int = 20

    @classmethod
    def load(cls, settings: Optional[dict] = None) -> "AnalysisConfig":
        a = (settings or {}).get("analysis", {})
        return cls(ai_enabled=_env_bool("ANALYSIS_AI_ENABLED", bool(a.get("ai_enabled", False))),
                ollama_enabled=_env_bool("OLLAMA_ENABLED", False),
                base_url=os.getenv("OLLAMA_BASE_URL", cls.base_url).rstrip("/"), model=os.getenv("OLLAMA_MODEL", cls.model),
                timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", cls.timeout)), temperature=float(os.getenv("OLLAMA_TEMPERATURE", cls.temperature)),
                num_ctx=int(os.getenv("OLLAMA_NUM_CTX", cls.num_ctx)), keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", cls.keep_alive),
                api_key=os.getenv("OLLAMA_API_KEY", ""), language=os.getenv("ANALYSIS_LANGUAGE", cls.language),
                seed=int(a.get("random_seed", 42)))


class OllamaError(Exception):
    pass


class OllamaUnavailable(OllamaError):
    pass


class OllamaClient:
    """Minimal synchronous client for a local or remote Ollama server (/api/tags and /api/chat)."""

    def __init__(self, config: AnalysisConfig):
        self.c = config
        self._health: Optional[tuple[float, dict]] = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.c.api_key}"} if self.c.api_key else {}

    def models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.c.base_url}/api/tags", headers=self._headers(), timeout=5.0)
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]
        except httpx.HTTPError as exc:
            raise OllamaUnavailable(f"Cannot reach Ollama at {self.c.base_url}: {exc}") from exc

    def health(self, max_age: float = 20.0) -> dict:
        if self._health and time.time() - self._health[0] < max_age:
            return self._health[1]
        info: dict[str, Any] = {"enabled": self.c.ollama_enabled, "base_url": self.c.base_url, "model": self.c.model, "reachable": False,
                                "model_installed": False, "models": []}
        try:
            names = self.models()
            info.update(reachable=True, models=names, model_installed=any(n == self.c.model or n.startswith(self.c.model + ":") for n in names))
        except OllamaUnavailable as exc:
            info["error"] = str(exc)
        self._health = (time.time(), info)
        return info

    def chat(self, messages: list[dict], temperature: Optional[float] = None) -> str:
        payload = {"model": self.c.model, "messages": messages, "stream": False, "keep_alive": self.c.keep_alive,
                "options": {"temperature": self.c.temperature if temperature is None else temperature, "num_ctx": self.c.num_ctx}}
        try:
            r = httpx.post(f"{self.c.base_url}/api/chat", json=payload, headers=self._headers(), timeout=self.c.timeout)
        except httpx.HTTPError as exc:
            raise OllamaUnavailable(f"Ollama request failed: {exc}") from exc
        if r.status_code == 404:
            raise OllamaError(f"Model '{self.c.model}' not found on the server. Run: ollama pull {self.c.model}")
        if r.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}")
        return str(r.json().get("message", {}).get("content", "")).strip()


# --------------------------------------------------------------------------------------
# Scenario emulator (machine learning)
# --------------------------------------------------------------------------------------
FEATURES = ["abs_lat", "lat", "coast_km", "elevation_m", "continentality", "base_temp", "base_precip", "log_pop", "lat_shift"]
TARGETS = {"d_temperature_c": "temperature change (C)", "d_precipitation_mm": "precipitation change (mm/yr)",
        "d_biodiversity": "biodiversity index change", "gdp_change_pct": "GDP change (%)", "population_change_pct": "population change (%)"}


def feature_table(result) -> pd.DataFrame:
    """One row per region: location features of the scenario and equilibrium outcomes versus the baseline."""
    eq, base = result.equilibrium, result.baseline
    if "climate" not in eq or "climate" not in base:
        return pd.DataFrame()
    rows = []
    for rid, c in eq["climate"].items():
        b = base["climate"].get(rid)
        if b is None:
            continue
        pop = (base.get("population") or {}).get(rid, {}).get("population_baseline", 0.0) or 0.0
        row = {"run_id": result.run_id, "region_id": rid, "abs_lat": abs(c["centroid_lat"]), "lat": c["centroid_lat"],
            "coast_km": c["distance_to_coast_km"], "elevation_m": c["elevation_m"], "continentality": c["continentality"],
            "base_temp": b["temperature_c"], "base_precip": b["precipitation_mm"], "log_pop": math.log10(pop + 1.0),
            "lat_shift": abs(c["centroid_lat"] - b["centroid_lat"]),
            "d_temperature_c": c["temperature_c"] - b["temperature_c"], "d_precipitation_mm": c["precipitation_mm"] - b["precipitation_mm"]}
        e0, e1 = (base.get("ecosystem") or {}).get(rid), (eq.get("ecosystem") or {}).get(rid)
        row["d_biodiversity"] = (e1["biodiversity_index"] - e0["biodiversity_index"]) if e0 and e1 else np.nan
        g0, g1 = (base.get("economy") or {}).get(rid), (eq.get("economy") or {}).get(rid)
        row["gdp_change_pct"] = (g1["gdp_musd"] / g0["gdp_musd"] - 1.0) * 100.0 if g0 and g1 and g0["gdp_musd"] > 0 else np.nan
        p1 = (eq.get("population") or {}).get(rid)
        row["population_change_pct"] = p1["population_change_pct"] if p1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


class ScenarioEmulator:
    """Random-forest surrogate trained on past simulation runs; predicts outcomes without re-running them."""
    MIN_ROWS = 60       # changed regions needed before the emulator is trained
    MIN_R2 = 0.5        # below this cross-validated R2 a target is reported as unreliable

    def __init__(self, seed: int = 42):
        self.seed, self.models, self.quality, self.n_rows = seed, {}, {}, 0
        self.ranges: dict[str, tuple[float, float]] = {}
        self.importances: dict[str, dict] = {}
        self.status_text = "not trained: run simulations that move or reshape many regions"

    def fit(self, tables: Sequence[pd.DataFrame]) -> dict:
        if not HAVE_SKLEARN:
            self.status_text = "scikit-learn is not installed"
            return self.status()
        tables = [t for t in tables if len(t)]
        df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        if df.empty:
            return self.status()
        df = df[(df["lat_shift"] > 0.01) | (df["d_temperature_c"].abs() > 0.01)]          # learn from regions that actually changed
        self.n_rows = len(df)
        if len(df) < self.MIN_ROWS:
            self.status_text = f"not trained: {len(df)} changed-region samples, need {self.MIN_ROWS}"
            return self.status()
        self.ranges = {f: (float(df[f].min()), float(df[f].max())) for f in FEATURES}
        groups = df["region_id"].values
        n_splits = int(min(5, len(set(groups))))
        for target in TARGETS:
            sub = df.dropna(subset=[target])
            if len(sub) < self.MIN_ROWS:
                continue
            x, y, g = sub[FEATURES].values, sub[target].values, sub["region_id"].values
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=self.seed, n_jobs=1)
            pred = cross_val_predict(rf, x, y, cv=GroupKFold(n_splits=min(n_splits, len(set(g)))), groups=g)   # unseen regions
            self.quality[target] = {"r2_cv": float(r2_score(y, pred)), "mae_cv": float(mean_absolute_error(y, pred)), "n": int(len(sub))}
            rf.fit(x, y)
            self.models[target] = rf
            self.importances[target] = dict(sorted(zip(FEATURES, map(float, rf.feature_importances_)), key=lambda kv: -kv[1])[:4])
        self.status_text = "trained" if self.models else "not trained: too little data per target"
        return self.status()

    def status(self) -> dict:
        return {"status": self.status_text, "trained_targets": list(self.models), "samples": self.n_rows, "quality": self.quality,
                "top_features": self.importances, "min_r2_for_reliable": self.MIN_R2}

    def predict(self, features: dict) -> dict:
        if not self.models:
            raise ValueError(f"Emulator unavailable: {self.status_text}")
        x = np.array([[features[f] for f in FEATURES]], float)
        warn = [f"{f}={features[f]:.3g} is outside the training range {self.ranges[f][0]:.3g}..{self.ranges[f][1]:.3g}"
                for f in FEATURES if not (self.ranges[f][0] <= features[f] <= self.ranges[f][1])]
        out = {}
        for target, rf in self.models.items():
            trees = np.array([t.predict(x)[0] for t in rf.estimators_])
            r2 = self.quality[target]["r2_cv"]
            out[target] = {"label": TARGETS[target], "value": float(trees.mean()), "p10": float(np.percentile(trees, 10)),
                        "p90": float(np.percentile(trees, 90)), "cv_r2": r2, "reliable": bool(r2 >= self.MIN_R2 and not warn)}
        return {"predictions": out, "extrapolation_warnings": warn,
                "note": "Statistical surrogate of past simulation runs, not a physical simulation; verify with a real run."}


# --------------------------------------------------------------------------------------
# The analysis engine
# --------------------------------------------------------------------------------------
class AnalysisEngine:
    """Impact analysis, statistics, comparison, ML and LLM interpretation for SimulationResult objects."""

    def __init__(self, settings: Optional[dict] = None, geo: Any = None, config: Optional[AnalysisConfig] = None):
        self.cfg = config or AnalysisConfig.load(settings)
        self.settings, self.geo = settings or {}, geo
        self.llm = OllamaClient(self.cfg)
        self.emulator = ScenarioEmulator(self.cfg.seed)
        self._tables: deque = deque(maxlen=12)
        self._seen: set[str] = set()
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._lock = threading.RLock()

    # ---- helpers
    def _names(self) -> dict[str, str]:
        return {i: str(n) for i, n in self.geo.regions["name"].items()} if self.geo is not None else {}

    def _weights(self, result, kind: str) -> dict[str, float]:
        """Area weights for environmental metrics, baseline population weights for human ones (equal if unknown)."""
        ids = list(result.baseline.get("climate", {}))
        if kind == "area" and self.geo is not None:
            return {i: float(self.geo.regions.at[i, "area_km2"] or 0.0) for i in ids if i in self.geo.regions.index}
        pop = result.baseline.get("population") or {}
        if kind == "pop" and pop:
            return {i: float(pop[i].get("population_baseline", 0.0) or 0.0) for i in pop}
        return {i: 1.0 for i in ids}

    # ---- impact analysis
    def analyze(self, result) -> dict:
        with self._lock:
            if result.run_id in self._cache:
                return self._cache[result.run_id]
        names = self._names()
        cats: dict[str, dict] = {}
        for cat, mod, metric, agg, good, scale, label in IMPACT_DEFS:
            d, b = result.delta.get(mod, {}), result.baseline.get(mod, {})
            vals = {r: v[metric] for r, v in d.items() if isinstance(v.get(metric), (int, float))}
            if not vals:
                continue
            if agg == "sum":
                total_d, total_b = sum(vals.values()), sum(b[r][metric] for r in vals if r in b and isinstance(b[r].get(metric), (int, float)))
                change = total_d / total_b * 100.0 if total_b else (total_d if "pct" in label else 0.0)
                if "(%)" not in label:
                    change = total_d / max(scale, 1.0) * scale          # absolute units (e.g. people)
                agg_value = total_d
            else:
                w = self._weights(result, "area" if cat in ("climate", "environment") else "pop")
                ws = np.array([w.get(r, 0.0) for r in vals]) if any(w.get(r, 0.0) > 0 for r in vals) else np.ones(len(vals))
                agg_value = float(np.average(list(vals.values()), weights=ws))
                change = agg_value
            sev = min(abs(change) / scale, 1.0)
            ranked = []
            for r, v in vals.items():
                base_v = b.get(r, {}).get(metric) if agg == "sum" else None
                rv = (v / base_v * 100.0 if base_v else 0.0) / scale if agg == "sum" else v / scale
                ranked.append((min(abs(rv), 3.0), r, v))
            cats.setdefault(cat, {"metrics": [], "_ranked": {}})
            cats[cat]["metrics"].append({"module": mod, "metric": metric, "label": label, "aggregate_delta": agg_value,
                                        "change_for_severity": change, "severity": sev, "good": good,
                                         "benefit": float(np.sign(change) * good * sev) if good else 0.0, "aggregation": agg})
            for score, r, v in ranked:
                cats[cat]["_ranked"].setdefault(r, []).append(score)
        out_cats: dict[str, dict] = {}
        for cat, info in cats.items():
            ms = info["metrics"]
            sev = float(0.5 * np.mean([m["severity"] for m in ms]) + 0.5 * max(m["severity"] for m in ms))
            ben = [m["benefit"] for m in ms if m["good"]]
            net = float(np.sum(ben))
            direction = "neutral" if sev < 0.1 or not ben else "mixed" if (max(ben) > 0.05 and min(ben) < -0.05) else "positive" if net > 0 else "negative" if net < 0 else "neutral"
            comp = sorted(((float(np.mean(s)), r) for r, s in info["_ranked"].items()), reverse=True)[:5]
            out_cats[cat] = {"severity": sev, "level": _level(sev), "direction": direction, "net_benefit": net,
                            "key_metrics": sorted(ms, key=lambda m: -m["severity"])[:6],
                            "most_affected": [{"region_id": r, "name": names.get(r, r), "score": s} for s, r in comp if s > 0]}
        overall = float(np.mean([c["severity"] for c in out_cats.values()])) if out_cats else 0.0
        nets = [c["net_benefit"] for c in out_cats.values()]
        analysis = {
            "run_id": result.run_id, "mode": result.mode, "horizon_years": result.horizon_years, "modules": result.modules,
            "overall": {"severity": overall, "level": _level(overall), "net_benefit": float(np.sum(nets)),
                        "direction": "neutral" if overall < 0.1 else "mixed" if (max(nets) > 0.05 and min(nets) < -0.05) else "positive" if sum(nets) > 0 else "negative"},
            "categories": out_cats, "dependencies": self.dependency_analysis(result), "uncertainty": self.uncertainty_report(result),
            "clusters": self.cluster_regions(result), "anomalies": self.detect_anomalies(result),
        }
        analysis = jsonable(analysis)
        with self._lock:
            self._cache[result.run_id] = analysis
            while len(self._cache) > self.cfg.cache_size:
                self._cache.popitem(last=False)
        return analysis

    def delta_frame(self, result, columns: Sequence[str] = DEP_METRICS) -> pd.DataFrame:
        """Regions x metrics table of deltas ('module.metric' columns), only regions that changed."""
        data: dict[str, dict] = {}
        for col in columns:
            mod, metric = col.split(".", 1)
            for rid, d in result.delta.get(mod, {}).items():
                if isinstance(d.get(metric), (int, float)):
                    data.setdefault(col, {})[rid] = d[metric]
        df = pd.DataFrame(data)
        return df[(df.abs() > 1e-9).any(axis=1)] if len(df) else df

    def dependency_analysis(self, result, min_abs: float = 0.5) -> dict:
        """Spearman correlation of regional deltas along the module chain (association, not proof of causation)."""
        df = self.delta_frame(result)
        df = df.loc[:, df.std() > 1e-12] if len(df) else df
        links = []
        if len(df) >= 15 and df.shape[1] >= 2:
            corr = df.corr(method="spearman")
            for i, a in enumerate(corr.columns):
                for b in corr.columns[i + 1:]:
                    rho = corr.at[a, b]
                    if abs(rho) >= min_abs:
                        up, down = sorted((a, b), key=lambda c: MODULE_ORDER.index(c.split(".")[0]))
                        links.append({"upstream": up, "downstream": down, "spearman": float(rho), "n": int(len(df))})
        links.sort(key=lambda l: -abs(l["spearman"]))
        return {"links": links[:12], "regions_changed": int(len(df)),
                "module_order": [m for m in MODULE_ORDER if m in result.modules],
                "note": "Correlations across regions follow the module dependency order; they indicate association, not proof of causation."}

    def uncertainty_report(self, result) -> dict:
        conf = {m: result.meta[m]["confidence"] for m in result.modules if m in result.meta}
        warns = [w for m in result.modules for w in result.meta.get(m, {}).get("warnings", [])] + list(result.warnings)
        robust = None
        clim = result.scenario.get("climate", {})
        ci = [(rid, c["uncertainty"]["temperature_c"]) for rid, c in clim.items() if c.get("uncertainty", {}).get("temperature_c")]
        if ci:
            d = result.delta["climate"]
            moved = [(rid, iv) for rid, iv in ci if abs(d.get(rid, {}).get("temperature_c", 0.0)) > 1e-6]
            if moved:
                robust = float(np.mean([abs(d[rid]["temperature_c"]) > (iv[1] - iv[0]) / 2.0 for rid, iv in moved]))
        worst = "low" if "low" in conf.values() else "medium" if "medium" in conf.values() else "high"
        return {"confidence_by_module": conf, "overall_confidence": worst if conf else "unknown", "warnings": list(dict.fromkeys(warns))[:8],
                "share_of_temperature_changes_exceeding_uncertainty": robust,
                "monte_carlo": any(result.meta.get(m, {}).get("uncertainty_method") == "monte_carlo" for m in result.modules)}

    # ---- machine learning on the result
    def _scaled_deltas(self, result):
        df = self.delta_frame(result)
        df = df.loc[:, df.std() > 1e-12] if len(df) else df
        if not HAVE_SKLEARN or len(df) < 12 or df.shape[1] < 2:
            return None, None
        return df.fillna(0.0), StandardScaler().fit_transform(df.fillna(0.0))

    def cluster_regions(self, result, k: int = 4) -> dict:
        df, z = self._scaled_deltas(result)
        if df is None:
            return {"available": False, "reason": "needs scikit-learn and at least 12 changed regions"}
        k = max(2, min(k, len(df) // 5))
        km = KMeans(n_clusters=k, n_init=10, random_state=self.cfg.seed).fit(z)
        names, out = self._names(), []
        for c in range(k):
            top = np.argsort(-np.abs(km.cluster_centers_[c]))[:2]
            words = [FEATURE_WORDS.get(df.columns[j], (df.columns[j] + " up", df.columns[j] + " down"))[0 if km.cluster_centers_[c][j] > 0 else 1] for j in top]
            members = list(df.index[km.labels_ == c])
            out.append({"cluster": c, "profile": " + ".join(words), "size": len(members), "examples": [names.get(m, m) for m in members[:5]]})
        return {"available": True, "method": "KMeans on standardised regional deltas", "clusters": sorted(out, key=lambda x: -x["size"])}

    def detect_anomalies(self, result, top: int = 8) -> dict:
        df, z = self._scaled_deltas(result)
        if df is None:
            return {"available": False}
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=self.cfg.seed).fit(z)
        score, names = iso.score_samples(z), self._names()
        rows = []
        for i in np.argsort(score)[:top]:
            j = np.argsort(-np.abs(z[i]))[:2]
            rows.append({"region_id": df.index[i], "name": names.get(df.index[i], df.index[i]), "anomaly_score": float(-score[i]),
                        "most_unusual": {df.columns[c]: float(z[i][c]) for c in j}})
        return {"available": True, "method": "IsolationForest on standardised regional deltas", "regions": rows}

    def learn(self, result, retrain: bool = True) -> dict:
        """Add a run to the emulator's training history (each run once) and optionally retrain."""
        with self._lock:
            if result.run_id not in self._seen:
                t = feature_table(result)
                if len(t):
                    self._tables.append(t)
                    self._seen.add(result.run_id)
            return self.emulator.fit(list(self._tables)) if retrain else self.emulator.status()

    def predict_relocation(self, result, region_id: str, lon: float, lat: float) -> dict:
        """Instant what-if: statistical estimate of a region's outcome if it were placed at (lon, lat)."""
        if self.geo is None:
            raise ValueError("predict_relocation needs a GeographicEngine (geo=...)")
        b = result.baseline["climate"][region_id]
        pop = (result.baseline.get("population") or {}).get(region_id, {}).get("population_baseline", 0.0) or 0.0
        coast = float(self.geo.coast_index("original").distance_to_coast_km(np.array([lon]), np.array([lat]))[0])
        feats = {"abs_lat": abs(lat), "lat": lat, "coast_km": coast, "elevation_m": b["elevation_m"], "continentality": 1.0 - math.exp(-coast / 1500.0),
                "base_temp": b["temperature_c"], "base_precip": b["precipitation_mm"], "log_pop": math.log10(pop + 1.0),
                "lat_shift": abs(lat - b["centroid_lat"])}
        res = self.emulator.predict(feats)
        res.update({"region_id": region_id, "target": {"lon": lon, "lat": lat}, "features": feats,
                    "distance_moved_km": float(haversine_km(b.get("centroid_lon", lon), b["centroid_lat"], np.array([lon]), np.array([lat]))[0]) if "centroid_lon" in b else None})
        return res

    # ---- statistics and comparison
    def statistics(self, result, source: str = "delta") -> dict:
        """Distribution of key metrics across regions (source: delta | scenario | baseline)."""
        table = getattr(result, source)
        out = {}
        for _, mod, metric, *_rest in IMPACT_DEFS:
            vals = {r: v[metric] for r, v in table.get(mod, {}).items() if isinstance(v.get(metric), (int, float))}
            if not vals:
                continue
            a = np.array(list(vals.values()), float)
            lo, hi = min(vals, key=vals.get), max(vals, key=vals.get)
            out[f"{mod}.{metric}"] = {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std()),
                                    "p5": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95)),
                                    "min": {"region_id": lo, "value": float(vals[lo])}, "max": {"region_id": hi, "value": float(vals[hi])},
                                    "share_changed": float(np.mean(np.abs(a) > 1e-9)) if source == "delta" else None}
        return jsonable({"source": source, "run_id": result.run_id, "metrics": out})

    def compare(self, results: dict[str, Any], top_regions: int = 5) -> dict:
        """Compare several scenario results: aggregate metrics, net benefit ranking and regional divergence."""
        if len(results) < 2:
            raise ValueError("Provide at least two results to compare")
        analyses = {n: self.analyze(r) for n, r in results.items()}
        table: dict[str, dict] = {}
        for n, a in analyses.items():
            for cat in a["categories"].values():
                for m in cat["key_metrics"]:
                    table.setdefault(f"{m['module']}.{m['metric']}", {"label": m["label"], "values": {}})["values"][n] = m["aggregate_delta"]
        ranking = sorted(({"scenario": n, "net_benefit": a["overall"]["net_benefit"], "severity": a["overall"]["severity"],
                        "level": a["overall"]["level"], "direction": a["overall"]["direction"]} for n, a in analyses.items()), key=lambda x: -x["net_benefit"])
        names_list, regional = list(results), {}
        first, second = names_list[0], names_list[1]
        for metric in ("economy.gdp_musd", "climate.temperature_c", "population.population_equilibrium"):
            mod, met = metric.split(".")
            da, db = results[first].delta.get(mod, {}), results[second].delta.get(mod, {})
            diff = sorted(((abs(da.get(r, {}).get(met, 0.0) - db.get(r, {}).get(met, 0.0)), r) for r in set(da) | set(db)), reverse=True)[:top_regions]
            regional[metric] = [{"region_id": r, "name": self._names().get(r, r), f"{first}": da.get(r, {}).get(met, 0.0), f"{second}": db.get(r, {}).get(met, 0.0)} for d, r in diff if d > 0]
        return jsonable({"scenarios": names_list, "metrics": table, "ranking_by_net_benefit": ranking,
                        "regional_divergence": {"between": [first, second], "metrics": regional},
                        "note": "Net benefit sums good/bad-weighted normalised changes; value judgements are built into IMPACT_DEFS."})

    def explain_region(self, result, region_id: str) -> dict:
        """Chain of the biggest changes of one region, module by module (in dependency order)."""
        chain = []
        for mod in MODULE_ORDER:
            d = result.delta.get(mod, {}).get(region_id)
            if not d:
                continue
            items = []
            for k, v in d.items():
                if k.startswith("_") or not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                vals = np.array([x[k] for x in result.delta[mod].values() if isinstance(x.get(k), (int, float))], float)
                sd = float(vals.std()) or 1.0
                items.append((abs(v) / sd, k, v))
            items.sort(reverse=True)
            top = [{"metric": k, "baseline": result.baseline[mod][region_id].get(k), "scenario": result.scenario[mod][region_id].get(k), "delta": v}
                for z, k, v in items[:3] if z > 0.2]
            if top or d.get("_changed"):
                chain.append({"module": mod, "changes": top, "category_changes": d.get("_changed", {})})
        return jsonable({"region_id": region_id, "name": self._names().get(region_id, region_id), "chain": chain})

    # ---- LLM interpretation
    def build_facts(self, result, region_id: Optional[str] = None, question: Optional[str] = None, max_chars: int = 7000) -> dict:
        a = self.analyze(result)
        facts: dict[str, Any] = {"scenario": {"mode": a["mode"], "horizon_years": a["horizon_years"], "modules": a["modules"]},
                                "overall": a["overall"], "categories": {}}
        for cat, info in a["categories"].items():
            facts["categories"][cat] = {"level": info["level"], "direction": info["direction"],
                                        "key_changes": [{"what": m["label"], "change": m["change_for_severity"]} for m in info["key_metrics"][:4]],
                                        "most_affected": [r["name"] for r in info["most_affected"][:3]]}
        ebm = result.summary.get("energy_balance_model")
        if ebm:
            facts["global_climate_response_c"] = ebm.get("global_mean_change_c")
        facts["links"] = [f"{l['upstream']} -> {l['downstream']} (rho={l['spearman']:.2f})" for l in a["dependencies"]["links"][:4]]
        facts["clusters"] = [f"{c['profile']} ({c['size']} regions)" for c in (a["clusters"].get("clusters") or [])[:4]]
        facts["confidence"] = a["uncertainty"]["overall_confidence"]
        facts["warnings"] = a["uncertainty"]["warnings"][:4]
        rids = [region_id] if region_id else []
        if question:
            q = question.lower()
            rids += [r for r, n in {**{r: r for r in result.baseline.get("climate", {})}, **self._names()}.items()
                    if (len(n) > 3 and n.lower() in q) or (len(r) == 3 and re.search(rf"\b{r.lower()}\b", q))][:2]
        if rids:
            facts["regions"] = [self.explain_region(result, r) for r in dict.fromkeys(rids)]
        facts = _sig(jsonable(facts))
        for key in ("clusters", "links", "warnings"):         # shrink if the sheet is too long for the context window
            if len(json.dumps(facts, ensure_ascii=False)) <= max_chars:
                break
            facts.pop(key, None)
        return facts

    @staticmethod
    def check_numbers(text: str, facts: dict) -> dict:
        """Numbers in the answer that cannot be found in the fact sheet (possible hallucinations)."""
        allowed: list[float] = []

        def walk(x: Any) -> None:
            if isinstance(x, bool):
                return
            if isinstance(x, (int, float)):
                allowed.append(float(x))
            elif isinstance(x, dict):
                [walk(v) for v in x.values()]
            elif isinstance(x, (list, tuple)):
                [walk(v) for v in x]
            elif isinstance(x, str):
                allowed.extend(float(m.replace(",", ".")) for m in re.findall(r"-?\d+(?:[.,]\d+)?", x))
        walk(facts)
        allowed += [a / d for a in list(allowed) for d in (1e3, 1e6, 1e9)]          # "385 million" for 3.85e8
        found = [float(m.replace(",", ".")) for m in re.findall(r"(?<![\w.])-?\d+(?:[.,]\d+)?", text)]
        bad = [n for n in found if abs(n) > 10 and not any(abs(abs(n) - abs(a)) <= max(0.02 * abs(a), 0.051) for a in allowed)]
        return {"checked": len(found), "unverified": bad[:10], "grounded": not bad}

    def rule_narrative(self, facts: dict, language: Optional[str] = None) -> str:
        t = TEXT.get(language or self.cfg.language, TEXT["en"])
        o = facts["overall"]
        parts = [t["overall"].format(level=t["level"][o["level"]], direction=t["direction"][o["direction"]])]
        top = sorted(facts["categories"].items(), key=lambda kv: {"severe": 3, "moderate": 2, "minor": 1, "negligible": 0}[kv[1]["level"]], reverse=True)[:3]
        items = [f"{t['cat'][c]} ({t['level'][i['level']]}: " + ", ".join(f"{k['what']} {_fmt(k['change'])}" for k in i["key_changes"][:2]) + ")" for c, i in top if i["level"] != "negligible"]
        if items:
            parts.append(t["cats"].format(items="; ".join(items)))
        names = list(dict.fromkeys(n for _, i in top for n in i["most_affected"]))[:5]
        if names:
            parts.append(t["regions"].format(items=", ".join(names)))
        if facts.get("links"):
            parts.append(t["links"].format(items="; ".join(facts["links"][:2])))
        parts += [t["conf"].format(conf=facts.get("confidence", "unknown")), t["caveat"]]
        return " ".join(parts)

    def explain(self, result, question: Optional[str] = None, region_id: Optional[str] = None, language: Optional[str] = None,
                use_llm: Optional[bool] = None) -> dict:
        """Natural-language interpretation. Uses Ollama when enabled and reachable; otherwise a rule-based text."""
        lang = language or self.cfg.language
        facts = self.build_facts(result, region_id, question)
        want_llm = self.cfg.ollama_enabled if use_llm is None else use_llm
        if want_llm:
            try:
                names = {"vi": "Vietnamese", "en": "English"}
                system = ("You are the analysis assistant of World Simulator, a what-if Earth simulation. Use ONLY the facts in the JSON. "
                        "Never invent or compute new numbers: quote numbers exactly as given. Always mention uncertainty and the confidence level. "
                        "The results are idealised model estimates, not forecasts. If the facts do not answer the question, say so. "
                        f"Answer in {names.get(lang, lang)}, in at most 8 sentences.")
                user = f"FACTS:\n{json.dumps(facts, ensure_ascii=False)}\n\nTASK: {question or 'Summarise the main impacts and the uncertainty.'}"
                text = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
                if text:
                    return {"text": text, "source": "ollama", "model": self.cfg.model, "grounding": self.check_numbers(text, facts), "facts": facts}
            except OllamaError as exc:
                logger.warning("Ollama unavailable, using rule-based narrative: %s", exc)
                return {"text": self.rule_narrative(facts, lang), "source": "rules", "fallback_reason": str(exc), "facts": facts}
        return {"text": self.rule_narrative(facts, lang), "source": "rules", "facts": facts}

    # ---- integration with simulation.py
    def run_ai_analysis(self, result) -> dict:
        """Body of the `ai_prediction` mode: impact analysis + ML (+ LLM narrative when enabled)."""
        a = self.analyze(result)
        out: dict[str, Any] = {"kind": "ai_assisted_analysis", "overall": a["overall"],
                            "categories": {c: {k: v for k, v in i.items() if k != "key_metrics"} for c, i in a["categories"].items()},
                            "dependencies": a["dependencies"], "uncertainty": a["uncertainty"], "clusters": a["clusters"], "anomalies": a["anomalies"],
                            "caveats": ["AI components interpret or emulate the scientific models; they do not replace them."]}
        if self.cfg.ai_enabled:
            out["emulator"] = self.learn(result)
            out["narrative"] = self.explain(result, use_llm=self.cfg.ollama_enabled)
            out["narrative"].pop("facts", None)
        else:
            out["caveats"].append("ANALYSIS_AI_ENABLED is off: emulator and LLM narrative were skipped.")
        return jsonable(out)

    def as_hook(self) -> Callable[[Any], dict]:
        """Pass to SimulationEngine(..., analysis_hook=analysis.as_hook())."""
        return self.run_ai_analysis

    def health(self) -> dict:
        return {"ai_enabled": self.cfg.ai_enabled, "language": self.cfg.language, "ollama": self.llm.health() if self.cfg.ollama_enabled else {"enabled": False},
                "sklearn": HAVE_SKLEARN, "emulator": self.emulator.status()}