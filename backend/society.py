"""
society.py - Human-system simulation: population, infrastructure, economy and geopolitics.

These modules plug into the dependency-based engine of simulation.py (via @register_module) and read the
natural-environment results (climate, ocean, hydrology, geology, ecosystem) from `ctx.results`.
Feedback loop: economy -> urbanisation (population) -> infrastructure -> economy (via `ctx.previous`).

Everything is evaluated on the original Earth (baseline) and on the modified world; scenario values are
ratios against the baseline, so the real-world starting point (Natural Earth population/GDP) is preserved.
All models are idealised and parameterised, NOT forecasts: every result carries assumptions and confidence.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import networkx as nx
import numpy as np
import shapely

try:  # works both as `backend.society` and as a top-level module
    from .geographic import EARTH_RADIUS_KM, geodesic_length_km
    from .simulation import ModuleOutput, RegionSample, SimulationContext, SimulationModule, register_module
except ImportError:  # pragma: no cover
    from geographic import EARTH_RADIUS_KM, geodesic_length_km
    from simulation import ModuleOutput, RegionSample, SimulationContext, SimulationModule, register_module

# --------------------------------------------------------------------------------------
# Reference data and small helpers
# --------------------------------------------------------------------------------------
# income class -> (GDP per capita USD, births per 1000, deaths per 1000); used when the data has gaps
INCOME_DEFAULTS = {"high": (42000.0, 11.0, 9.5), "upper": (9000.0, 14.0, 7.5),
                "lower": (3000.0, 22.0, 7.0), "low": (900.0, 33.0, 8.0)}
WATER_STRESS = {"sufficient": 0.1, "stress": 0.5, "scarcity": 0.75, "absolute_scarcity": 0.95, None: 0.2}


def _c01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _lg(x: float) -> float:
    return math.log(max(x, 1e-9))


def _ratio(a: float, b: float, lo: float = 0.05, hi: float = 5.0) -> float:
    """a / b limited to [lo, hi]; 1.0 when there is nothing to compare with."""
    return min(max(a / b, lo), hi) if b else 1.0


def _dev(gdppc: float) -> float:
    """HDI-like development index (0..1) from GDP per capita, log-scaled between 250 and 75,000 USD."""
    return _c01((_lg(gdppc) - _lg(250.0)) / (_lg(75000.0) - _lg(250.0)))


def _logistic(x: float, k: float = 1.0) -> float:
    return 1.0 / (1.0 + math.exp(-k * x))


def income_class(props: dict) -> str:
    g = str(props.get("income_group") or "").lower()
    for key in ("high", "upper", "lower", "low"):   # 'lower' must be tested before 'low'
        if key in g:
            return key
    return "upper"


def baseline_profile(rs: RegionSample) -> dict:
    """Real-world starting point of a region: GDP (million USD), GDP per capita, birth and death rates."""
    gdppc0, birth, death = INCOME_DEFAULTS[income_class(rs.properties)]
    gdp = rs.properties.get("gdp_musd")
    gdp = float(gdp) if isinstance(gdp, (int, float)) and gdp > 0 else gdppc0 * rs.population / 1e6
    gdppc = gdp * 1e6 / rs.population if rs.population > 0 else gdppc0
    return {"gdp_musd": gdp, "gdppc": gdppc, "birth": birth, "death": death}


def current_gdppc(ctx: SimulationContext, rid: str, rs: RegionSample) -> float:
    """GDP per capita from the previous economy iteration (feedback) or the real-world baseline."""
    prev = ctx.previous.get("economy")
    if prev and rid in prev.regions and prev.regions[rid].get("gdp_per_capita_usd"):
        return float(prev.regions[rid]["gdp_per_capita_usd"])
    return baseline_profile(rs)["gdppc"]


def _cache(world, key, build):
    if key not in world._layer_cache:
        world._layer_cache[key] = build()
    return world._layer_cache[key]


def world_arrays(world) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """(region ids, centroid lon, centroid lat, great-circle distance matrix in km) of a world view."""
    def build():
        ids = world.region_ids()
        lon = np.array([world.sample(r).centroid_lon for r in ids])
        lat = np.array([world.sample(r).centroid_lat for r in ids])
        p, l = np.radians(lat), np.radians(lon)
        a = np.sin((p[:, None] - p[None, :]) / 2) ** 2 + np.cos(p)[:, None] * np.cos(p)[None, :] * np.sin((l[:, None] - l[None, :]) / 2) ** 2
        return ids, lon, lat, 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return _cache(world, ("society_arrays",), build)


def adjacency(world) -> tuple[dict, dict]:
    """Land neighbours {region: {neighbour: border km}} and sea neighbours (within ~400 km) of every region."""
    def build():
        ids = world.region_ids()
        geoms = [world.regions.at[i, "geometry"] for i in ids]
        tree = shapely.STRtree(geoms)
        land = {i: {} for i in ids}
        sea = {i: set() for i in ids}
        for a, i in enumerate(ids):
            for b in tree.query(geoms[a], predicate="intersects"):
                j = ids[int(b)]
                if j == i or j in land[i]:
                    continue
                km = geodesic_length_km(geoms[a].boundary.intersection(geoms[int(b)].boundary))
                land[i][j] = land[j][i] = max(km, 1.0)       # overlapping regions count as neighbours too
            for b in tree.query(geoms[a], predicate="dwithin", distance=3.6):   # ~400 km in degrees
                j = ids[int(b)]
                if j != i and j not in land[i]:
                    sea[i].add(j)
        return land, sea
    return _cache(world, ("society_adjacency",), build)


def trade_network(world) -> dict[str, dict]:
    """Network analysis: land links between neighbours + sea links between coastal regions (6 nearest)."""
    def build():
        ids, _, _, dist = world_arrays(world)
        land, _ = adjacency(world)
        idx = {r: k for k, r in enumerate(ids)}
        g = nx.Graph()
        g.add_nodes_from(ids)
        for i, nb in land.items():
            for j in nb:
                g.add_edge(i, j, weight=float(dist[idx[i], idx[j]]) + 200.0)
        coastal = [k for k, r in enumerate(ids) if world.sample(r).coast_km.min() < 150.0]
        for a in coastal:
            order = [b for b in np.argsort(dist[a]) if b != a and b in set(coastal)][:6]
            for b in order:
                if dist[a, b] < 4500.0:
                    g.add_edge(ids[a], ids[b], weight=float(dist[a, b]) * 0.35 + 300.0)   # sea freight is cheaper per km
        close = nx.closeness_centrality(g, distance="weight", wf_improved=True)
        between = nx.betweenness_centrality(g, weight="weight", normalized=True)
        return {r: {"closeness": close[r] * 5000.0, "betweenness": between[r], "degree": g.degree(r)} for r in ids}
    return _cache(world, ("society_network",), build)


class SocietyModule(SimulationModule):
    """Shared helpers for society modules."""
    sources = ("Natural Earth population and GDP", "Natural-environment module results", "Parameterised socio-economic relations")

    def finish(self, ctx: SimulationContext, out: dict, glob: dict, t0: float, warn: Optional[list] = None) -> ModuleOutput:
        return ModuleOutput(out, glob, self.make_meta(ctx, warn or [], time.time() - t0))


# --------------------------------------------------------------------------------------
# Population, settlement and migration
# --------------------------------------------------------------------------------------
@register_module
class PopulationModule(SocietyModule):
    name = "population"
    depends_on = ("geographic", "climate", "ocean", "hydrology", "geology", "ecosystem")
    feedback_from = ("economy",)
    tau_years = 40.0
    state_scale = 1.0
    assumptions = (
        "Today's population sits at the carrying capacity of today's habitability; a changed habitability or area scales the capacity proportionally.",
        "Habitability = comfort^0.3 x water^0.25 x food^0.25 x safety^0.2 (climate comfort, water per person, agricultural suitability, hazards).",
        "Displaced people migrate by a gravity model (headroom of other regions, 2,500 km distance decay); the rest is reported as stranded.",
        "Urbanisation is a logistic function of GDP per capita (fed back from the economy module).",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim, hyd, eco = ctx.results["climate"], ctx.results["hydrology"], ctx.results["ecosystem"]
        geo, ocean = ctx.results["geology"], ctx.results["ocean"]
        ids, _, _, dist = world_arrays(ctx.world)
        n = len(ids)
        p0, cap = np.zeros(n), np.zeros(n)
        out: dict[str, dict] = {}
        for k, rid in enumerate(ids):
            rs, c, h, e, g, o = ctx.world.sample(rid), clim.regions[rid], hyd.regions[rid], eco.regions[rid], geo.regions[rid], ocean.regions[rid]
            prof = baseline_profile(rs)
            comfort = _c01(1.0 - 0.5 * c["heat_extreme_index"] - 0.4 * c["cold_extreme_index"]) * math.exp(-(((c["temperature_c"] - 16.0) / 14.0) ** 2))
            per_cap = h["water_per_capita_m3"]
            water = _c01(math.log10(max(per_cap, 1.0) / 100.0) / math.log10(50.0)) if per_cap is not None else _c01(h["runoff_mm"] / 400.0)
            food = math.sqrt(_c01(e["agricultural_suitability"]))
            hazard = (0.4 * (g["seismic_hazard_index"] or 0.0) + 0.15 * (g["volcanic_hazard_index"] or 0.0) + 0.3 * c["flood_risk_index"]
                      + 0.2 * c["tropical_cyclone_index"] + 0.15 * o["sea_level_rise_exposure_index"] + 0.1 * c["windstorm_index"])
            safety = 1.0 - min(hazard, 0.9)
            hab = (1.05 if o["coastal_fraction"] > 0.2 else 1.0) * max(comfort, 0.02) ** 0.3 * max(water, 0.02) ** 0.25 * max(food, 0.02) ** 0.25 * max(safety, 0.02) ** 0.2
            base = ctx.base_region("population", rid)
            hab0 = base["habitability_index"] if base else hab
            area0 = ctx.world.baseline_area.get(rid, rs.area_km2) or rs.area_km2
            p0[k] = rs.population
            cap[k] = rs.population * _ratio(hab, hab0, 0.05, 5.0) * (rs.area_km2 / area0 if area0 else 1.0)
            gdppc = current_gdppc(ctx, rid, rs)
            out[rid] = {
                "habitability_index": hab, "comfort_index": comfort, "water_index": water, "food_index": food, "safety_index": safety,
                "population_baseline": rs.population, "population_equilibrium": cap[k],
                "population_change_pct": (cap[k] / rs.population - 1.0) * 100.0 if rs.population > 0 else 0.0,
                "density_per_km2": rs.population / rs.area_km2 if rs.area_km2 > 0 else 0.0,
                "density_equilibrium_per_km2": cap[k] / rs.area_km2 if rs.area_km2 > 0 else 0.0,
                "birth_rate_per_1000": prof["birth"], "death_rate_per_1000": prof["death"],
                "natural_growth_pct": (prof["birth"] - prof["death"]) / 10.0,
                "urbanization_pct": float(np.clip(100.0 * _logistic(_lg(gdppc / 3500.0), 1.1), 10.0, 95.0)),
            }
        # gravity migration: people lost by shrinking regions move to regions with spare capacity
        deficit, headroom = np.maximum(p0 - cap, 0.0), np.maximum(cap - p0, 0.0)
        w = headroom[None, :] * np.exp(-dist / 2500.0)
        np.fill_diagonal(w, 0.0)
        s = w.sum(axis=1)
        flows = np.minimum(deficit, s)[:, None] * w / np.where(s > 0, s, 1.0)[:, None]
        arrive = flows.sum(axis=0)
        flows *= np.where(arrive > headroom, headroom / np.maximum(arrive, 1e-9), 1.0)[None, :]
        emig, imm = flows.sum(axis=1), flows.sum(axis=0)
        for k, rid in enumerate(ids):
            out[rid].update({"emigrants": float(emig[k]), "immigrants": float(imm[k]), "displaced_people": float(deficit[k]),
                            "stranded_people": float(max(deficit[k] - emig[k], 0.0)), "net_migration": float(imm[k] - emig[k])})
        top = np.dstack(np.unravel_index(np.argsort(-flows.ravel())[:25], flows.shape))[0]
        glob = {"world_population_baseline": float(p0.sum()), "world_population_equilibrium": float(cap.sum()),
                "total_displaced": float(deficit.sum()), "total_stranded": float(sum(v["stranded_people"] for v in out.values())),
                "migration_flows": [{"from": ids[a], "to": ids[b], "people": float(flows[a, b])} for a, b in top if flows[a, b] > 1.0]}
        return self.finish(ctx, out, glob, t0)

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["urbanization_pct"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Infrastructure and living conditions
# --------------------------------------------------------------------------------------
@register_module
class InfrastructureModule(SocietyModule):
    name = "infrastructure"
    depends_on = ("geographic", "climate", "ocean", "hydrology", "geology", "population")
    tau_years = 15.0
    state_scale = 1.0
    assumptions = (
        "Services follow GDP per capita (logistic/log laws); climate changes energy demand through heating and cooling degree days.",
        "Road density falls with rugged terrain and low population density; ports follow coastline length; airports follow population and development.",
        "Infrastructure risk = natural-hazard exposure x (1.3 - resilience), where resilience grows with development.",
        "Infrastructure is sized for the equilibrium population; building it takes time (see tau_years).",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim, hyd, geo, ocean, pop = (ctx.results[k] for k in ("climate", "hydrology", "geology", "ocean", "population"))
        out: dict[str, dict] = {}
        for rid in ctx.world.region_ids():
            ctx.check()
            rs, c, h, g, o, p = ctx.world.sample(rid), clim.regions[rid], hyd.regions[rid], geo.regions[rid], ocean.regions[rid], pop.regions[rid]
            people, gdppc = p["population_equilibrium"], current_gdppc(ctx, rid, rs)
            dev = _dev(gdppc)
            t_m = np.array(c["monthly_temperature_c"])
            hdd, cdd = float(np.sum(np.maximum(18.0 - t_m, 0.0) * 30.4)), float(np.sum(np.maximum(t_m - 22.0, 0.0) * 30.4))
            kwh_pc = 300.0 * (gdppc / 1000.0) ** 0.8 + 0.6 * hdd + 0.3 * cdd
            rugged = _c01(rs.elev_std / 800.0 + max(rs.elev_mean - 1500.0, 0.0) / 4000.0)
            density = people / rs.area_km2 if rs.area_km2 > 0 else 0.0
            road = (0.03 + 1.2 * dev ** 2 * (0.3 + 0.7 * _c01(density / 200.0))) * (1.0 - 0.5 * rugged)
            port = 0.0 if o["is_landlocked"] else _c01(math.log1p(o["coastline_km"] / 300.0) / 3.0) * (0.4 + 0.6 * dev)
            airport = _c01(0.5 * dev + 0.5 * _c01(math.log10(people / 1e5 + 1.0) / 2.5))
            elec = 100.0 * _logistic(_lg(gdppc / 1200.0), 1.3)
            internet = 100.0 * _logistic(_lg(gdppc / 2500.0), 1.2)
            stress = WATER_STRESS.get(h["water_stress_class"], 0.2)
            health, edu = _c01(1.05 * dev - 0.1 * c["heat_extreme_index"]), _c01(0.9 * dev + 0.1)
            housing = _c01(density / (600.0 * max(p["habitability_index"], 0.05)))
            services = float(np.mean([elec / 100.0, 1.0 - stress, health, edu, internet / 100.0]))
            hazard = (0.4 * (g["seismic_hazard_index"] or 0.0) + 0.2 * (g["volcanic_hazard_index"] or 0.0) + 0.3 * c["flood_risk_index"]
                      + 0.25 * c["tropical_cyclone_index"] + 0.2 * o["sea_level_rise_exposure_index"] + 0.1 * c["windstorm_index"])
            out[rid] = {
                "electricity_access_pct": elec, "energy_demand_twh": people * kwh_pc / 1e9, "energy_per_capita_kwh": kwh_pc,
                "heating_degree_days": hdd, "cooling_degree_days": cdd, "road_density_km_per_km2": road,
                "railway_density_km_per_km2": road * 0.08 * (0.5 + dev), "seaport_index": port, "airport_index": airport,
                "connectivity_index": 0.4 * min(road, 1.0) + 0.3 * port + 0.3 * airport, "water_supply_stress": stress,
                "internet_penetration_pct": internet, "healthcare_index": health, "education_index": edu,
                "housing_pressure_index": housing, "public_services_index": services,
                "infrastructure_risk_index": _c01(hazard * (1.3 - (0.3 + 0.7 * dev))),
                "living_conditions_index": _c01(0.5 * services + 0.3 * p["habitability_index"] + 0.2 * (1.0 - housing)),
                "development_index": dev, "gdp_per_capita_used_usd": gdppc,
            }
        return self.finish(ctx, out, {"energy_demand_twh": float(sum(v["energy_demand_twh"] for v in out.values()))}, t0)

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["electricity_access_pct"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Economy, trade and resources
# --------------------------------------------------------------------------------------
@register_module
class EconomyModule(SocietyModule):
    name = "economy"
    depends_on = ("geographic", "climate", "ocean", "hydrology", "ecosystem", "population", "infrastructure")
    tau_years = 12.0
    state_scale = 100.0
    assumptions = (
        "GDP = baseline GDP x (agriculture, industry, services share x sector factor) x climate productivity x hazard-loss ratio.",
        "Agriculture follows agricultural suitability and water; industry follows workforce, connectivity and electricity; services follow workforce, trade centrality and urbanisation.",
        "Climate productivity has a quadratic penalty away from 13 deg C (shape of Burke et al. 2015, simplified).",
        "Trade uses a gravity model calibrated on the original Earth (mean openness 25 % of GDP); centrality comes from a land+sea network.",
        "Resources listed in properties.resources travel with the region; renewable potential assumes 0.5 % of land is used at 18 % efficiency.",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        clim, hyd, eco, ocean, pop, inf = (ctx.results[k] for k in ("climate", "hydrology", "ecosystem", "ocean", "population", "infrastructure"))
        ids, _, _, dist = world_arrays(ctx.world)
        net = trade_network(ctx.world)
        n = len(ids)
        gdp, out = np.zeros(n), {}
        for k, rid in enumerate(ids):
            ctx.check()
            rs, c, h, e, o, p, f = ctx.world.sample(rid), clim.regions[rid], hyd.regions[rid], eco.regions[rid], ocean.regions[rid], pop.regions[rid], inf.regions[rid]
            prof = baseline_profile(rs)
            bc, be, bp, bf, bn = (ctx.base_region(m, rid) for m in ("climate", "ecosystem", "population", "infrastructure", "economy"))
            pr = _ratio(p["population_equilibrium"], rs.population, 0.02, 10.0) if rs.population > 0 else 1.0
            g0 = prof["gdppc"]
            agri = float(np.clip(0.35 - 0.075 * _lg(g0 / 500.0), 0.01, 0.45))
            ind = float(np.clip(0.20 + 0.045 * _lg(g0 / 500.0) - 0.04 * max(0.0, _lg(g0 / 12000.0)), 0.12, 0.38))
            serv = 1.0 - agri - ind
            f_agri = _ratio(e["agricultural_suitability"], be["agricultural_suitability"] if be else 0, 0.1, 3.0) ** 0.8 * _ratio(p["water_index"], bp["water_index"] if bp else 0, 0.3, 2.0) ** 0.2
            cent = net[rid]["closeness"]
            f_ind = pr ** 0.6 * _ratio(f["connectivity_index"], bf["connectivity_index"] if bf else 0, 0.2, 3.0) ** 0.4 * _ratio(f["electricity_access_pct"], bf["electricity_access_pct"] if bf else 0, 0.3, 2.0) ** 0.2
            f_serv = pr ** 0.7 * _ratio(cent, bn["trade_centrality"] if bn else 0, 0.3, 3.0) ** 0.3 * _ratio(p["urbanization_pct"], bp["urbanization_pct"] if bp else 0, 0.5, 2.0) ** 0.1
            prod = lambda t: max(0.5, 1.0 - 0.0006 * (t - 13.0) ** 2)
            cp_ratio = _ratio(prod(c["temperature_c"]), prod(bc["temperature_c"]) if bc else 0, 0.5, 1.5)
            loss = 0.02 * f["infrastructure_risk_index"]
            loss0 = 0.02 * bf["infrastructure_risk_index"] if bf else loss
            gdp[k] = prof["gdp_musd"] * (agri * f_agri + ind * f_ind + serv * f_serv) * cp_ratio * (1.0 - loss) / (1.0 - loss0)
            cap = p["population_equilibrium"]
            area_ha = rs.area_km2 * 100.0
            production = area_ha * 0.45 * e["agricultural_suitability"] * 6e6              # kcal / yr
            b_prod = (ctx.world.baseline_area.get(rid, rs.area_km2) * 100.0 * 0.45 * be["agricultural_suitability"] * 6e6) if be else production
            solar = rs.area_km2 * 1e6 * 0.005 * c["solar_radiation_wm2"] * 0.18 / 1e9 * 8.76      # TWh / yr
            wind = rs.area_km2 * 1e6 * 0.005 * 0.45 * 0.5 * 1.2 * c["wind_speed_ms"] ** 3 * 0.35 / 1e9 * 8.76 / 10.0
            hydro_gw = 9.81 * h["runoff_volume_km3"] * 1e9 / 3.156e7 * 0.5 * rs.elev_mean * 0.3 / 1e6
            renew = solar + wind + hydro_gw * 8.76 * 0.4
            res = rs.properties.get("resources") or []
            out[rid] = {
                "sector_shares": {"agriculture": agri, "industry": ind, "services": serv},
                "sector_factors": {"agriculture": f_agri, "industry": f_ind, "services": f_serv},
                "climate_productivity": prod(c["temperature_c"]), "expected_annual_loss_pct": loss * 100.0,
                "trade_centrality": cent, "trade_betweenness": net[rid]["betweenness"], "network_degree": net[rid]["degree"],
                "shipping_route_access_index": 0.0 if o["is_landlocked"] else _c01(math.log1p(o["coastline_km"] / 500.0) / 3.0) * (0.5 + 0.5 * _c01(cent / 0.8)),
                "aviation_route_index": _c01(0.5 * f["airport_index"] + 0.5 * _c01(cent / 0.8)),
                "agricultural_production_pkcal": production / 1e15,
                "food_per_capita_ratio": _ratio(production / max(cap, 1.0), b_prod / rs.population if b_prod > 0 else 0.0, 0.0, 5.0) if rs.population > 0 else 1.0,
                "solar_potential_twh": solar, "wind_potential_twh": wind, "hydropower_potential_gw": hydro_gw, "renewable_potential_twh": renew,
                "energy_self_sufficiency": min(renew / max(f["energy_demand_twh"], 1e-6), 10.0),
                "resources": res, "resource_endowment_index": _c01(len(res) / 5.0), "economic_development_index": 0.0,
            }
        # gravity trade, calibrated on the original Earth and reused for the scenario
        d = (dist + 300.0) ** 1.1
        raw = np.outer(gdp, gdp) / d
        np.fill_diagonal(raw, 0.0)
        safe = np.maximum(gdp, 1.0)
        base_g = ctx.baseline["economy"].globals.get("gravity_G") if ctx.baseline and "economy" in ctx.baseline else None
        gravity = base_g or 0.25 / max(float(np.mean(raw.sum(axis=1)[gdp > 0] / safe[gdp > 0])), 1e-12)
        trade = gravity * raw
        for k, rid in enumerate(ids):
            row = trade[k]
            order = [j for j in np.argsort(-row)[:5] if row[j] > 0]
            pc = gdp[k] * 1e6 / max(pop.regions[rid]["population_equilibrium"], 1.0)
            out[rid].update({
                "gdp_musd": float(gdp[k]), "gdp_per_capita_usd": float(pc), "trade_openness": float(row.sum() / safe[k]),
                "top_trade_partners": [{"region_id": ids[j], "share": float(row[j] / row.sum())} for j in order],
                "economic_development_index": _dev(float(pc)),
            })
        glob = {"world_gdp_musd": float(gdp.sum()), "gravity_G": float(gravity), "total_renewable_potential_twh": float(sum(v["renewable_potential_twh"] for v in out.values()))}
        return self.finish(ctx, out, glob, t0)

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["gdp_per_capita_usd"] for r in sorted(out.regions)])


# --------------------------------------------------------------------------------------
# Geopolitics: borders, neighbours, relations, strategic position
# --------------------------------------------------------------------------------------
@register_module
class GeopoliticsModule(SocietyModule):
    name = "geopolitics"
    depends_on = ("geographic", "ocean", "hydrology", "economy")
    tau_years = 10.0
    state_scale = 0.05
    assumptions = (
        "Neighbours are regions whose polygons touch or overlap; sea neighbours lie within ~400 km (degrees approximation).",
        "Pair tension = border length, water stress, economic asymmetry, NEW borders created by the scenario and declared shared zones; it is a risk proxy, not a prediction of conflict.",
        "Influence mixes GDP, population and trade-network position; strategic advantage mixes access to the sea, centrality, food security, energy and resources.",
    )

    def run(self, ctx: SimulationContext) -> ModuleOutput:
        t0 = time.time()
        econ, hyd, ocean = ctx.results["economy"], ctx.results["hydrology"], ctx.results["ocean"]
        ids = ctx.world.region_ids()
        land, sea = adjacency(ctx.world)
        gdp = {r: max(econ.regions[r]["gdp_musd"], 1.0) for r in ids}
        pops = {r: econ.regions[r]["gdp_musd"] * 1e6 / max(econ.regions[r]["gdp_per_capita_usd"], 1.0) for r in ids}
        tot_gdp, tot_pop = sum(gdp.values()), max(sum(pops.values()), 1.0)
        pair: dict[tuple, dict] = {}
        out: dict[str, dict] = {}
        for rid in ids:
            base = ctx.base_region("geopolitics", rid)
            base_nb = set(base["neighbors"]) if base else set(land[rid])
            shared = {z["with"]: z["area_km2"] for z in (ctx.world.sample(rid).properties.get("shared_zones") or [])}
            rels = []
            for nb, km in land[rid].items():
                key = tuple(sorted((rid, nb)))
                stress = min(WATER_STRESS.get(hyd.regions[rid]["water_stress_class"], 0.2), WATER_STRESS.get(hyd.regions[nb]["water_stress_class"], 0.2))
                t = _c01(0.2 * _c01(math.log10(1.0 + km) / 4.0) + 0.25 * stress + 0.2 * _c01(abs(_lg(gdp[rid] / gdp[nb])) / 4.0)
                         + 0.2 * (0.0 if nb in base_nb else 1.0) + 0.15 * (1.0 if nb in shared else 0.0))
                pair[key] = {"a": key[0], "b": key[1], "tension": t, "border_km": km, "new_border": nb not in base_nb}
                rels.append({"region_id": nb, "tension": t, "border_km": km})
            rels.sort(key=lambda x: -x["tension"])
            out[rid] = {
                "neighbors": sorted(land[rid]), "neighbor_count": len(land[rid]), "sea_neighbors": sorted(sea[rid]),
                "border_length_km": float(sum(land[rid].values())), "is_landlocked": bool(ocean.regions[rid]["is_landlocked"]),
                "new_neighbors": sorted(set(land[rid]) - base_nb), "lost_neighbors": sorted(base_nb - set(land[rid])),
                "shared_zone_count": len(shared), "most_tense_neighbors": rels[:3],
                "tension_index": float(np.mean([r["tension"] for r in rels[:3]])) if rels else 0.0,
            }
        cents = {r: econ.regions[r]["trade_centrality"] for r in ids}
        cmax = max(cents.values()) or 1.0
        for rid in ids:
            e = econ.regions[rid]
            out[rid]["influence_index"] = _c01(0.5 * math.sqrt(gdp[rid] / tot_gdp * 10.0) + 0.2 * math.sqrt(pops[rid] / tot_pop * 10.0) + 0.3 * cents[rid] / cmax)
            out[rid]["strategic_advantage_index"] = _c01(
                0.3 * (0.0 if out[rid]["is_landlocked"] else e["shipping_route_access_index"]) + 0.2 * cents[rid] / cmax
                + 0.2 * min(e["food_per_capita_ratio"], 1.0) + 0.2 * min(e["energy_self_sufficiency"], 1.0) + 0.1 * e["resource_endowment_index"])
        top = sorted(pair.values(), key=lambda x: -x["tension"])[:15]
        glob = {"highest_tension_pairs": top, "new_border_pairs": sum(1 for p in pair.values() if p["new_border"]),
                "regions_with_new_neighbors": sum(1 for v in out.values() if v["new_neighbors"])}
        return self.finish(ctx, out, glob, t0)

    def state_vector(self, out: ModuleOutput) -> np.ndarray:
        return np.array([out.regions[r]["tension_index"] for r in sorted(out.regions)])