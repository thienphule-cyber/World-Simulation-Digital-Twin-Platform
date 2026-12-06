/* World Simulator - frontend (CesiumJS globe + Plotly dashboards), talks to the FastAPI backend in /api. */
(() => {
"use strict";

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
const E = (id) => document.getElementById(id);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const num = (id, fallback = 0) => { const v = parseFloat(E(id).value); return Number.isFinite(v) ? v : fallback; };

function fmt(x) {
  if (x == null || !Number.isFinite(x)) return "–";
  const a = Math.abs(x);
  if (a >= 1e9) return (x / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (x / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (x / 1e3).toFixed(1) + "k";
  if (a >= 100) return x.toFixed(0);
  if (a >= 1) return x.toFixed(2);
  return a === 0 ? "0" : x.toPrecision(2);
}
const signed = (x) => (x > 0 ? "+" : "") + fmt(x);
const cls = (x) => (x > 0 ? "pos" : x < 0 ? "neg" : "");

// ---------------------------------------------------------------------------------------------
// Translations (static labels use data-i18n attributes; dynamic texts use t())
// ---------------------------------------------------------------------------------------------
const I18N = {
  en: {
    undo: "Undo", redo: "Redo", reset: "Reset", tab_regions: "Regions", tab_modify: "Modify", tab_sim: "Simulate", tab_insights: "Insights", tab_scen: "Scenarios",
    search: "Search regions…", t_polygon: "Countries", t_city: "Cities", all_continents: "All continents", click_hint: "Click a region on the globe.",
    layers: "Layers", l_cities: "Cities", l_rivers: "Rivers", l_lakes: "Lakes", l_plates: "Plate boundaries", l_ghost: "Original outlines of moved regions", l_light: "Day/night lighting",
    color_by: "Colour by", c_continent: "Continent", c_changed: "Changed regions", c_metric: "Simulation metric",
    selection: "Selection", clear: "Clear", add_continent: "Add a whole continent…", policy: "When regions overlap", p_ask: "Ask me", p_moved: "Moved region wins",
    p_orig: "Existing regions win", p_merge: "Keep a shared zone", p_reject: "Reject the change", relocate: "Relocate (rigid)", spin: "Spin °", children: "Move cities, rivers and lakes too",
    pick: "Pick on globe", apply: "Apply", shape: "Shape and terrain", rotate: "Rotate °", scale: "Scale ×", buffer: "Grow/shrink coast (km)", elev_off: "Elevation +m", elev_scale: "Relief ×",
    create: "Create a landmass", name: "Name", population: "Population", elev_mean: "Mean elevation (m)", draw: "Draw on globe", finish: "Finish", cancel: "Cancel", merge: "Merge selected",
    remove: "Remove selected", history: "Change history", mode: "Mode", m_instant: "Instant analysis", m_sci: "Scientific simulation", m_ai: "AI prediction", horizon: "Years ahead", run: "Run simulation",
    stale: "The world changed after this run: results are outdated.", map_metric: "Map metric", s_delta: "Change vs original", s_scenario: "Scenario value", s_baseline: "Original value",
    timeline: "Timeline of selected regions", run_timeline: "Compute 1 / 10 / 50 / 100 years", impact: "Analyse impact", explain: "Explain results", ask: "Ask a question (optional)",
    explain_btn: "Explain", predict: "Instant what-if (AI emulator)", predict_btn: "Pick a target for the selected region", new_sc: "New scenario", desc: "Description", tags: "tags, comma separated",
    from_original: "From original Earth", from_current: "From current world", save_active: "Save active", compare: "Compare checked", import: "Import",
    loading_earth: "Loading Earth data…", no_cesium: "CesiumJS could not be loaded (check your network).", server_err: "Server error", online: "ready", loading: "loading",
    hint_pick: "Click a point on the globe (Esc to cancel)", hint_draw: "Click to add points, then press Finish (Esc to cancel)", select_first: "Select at least one region first.",
    changed: "Change applied", overlap_title: "Regions overlap", overlap_msg: "This change overlaps other regions. Choose how to resolve it:", rejected: "Change rejected",
    confirm_reset: "Reset to the original Earth? Unsaved changes are lost.", confirm_remove: "Remove the selected regions (with their cities, rivers and lakes)?", confirm_load: "Loading a scenario replaces the current world. Continue?",
    delete_sc: "Delete this scenario?", running: "Running…", done: "Done", no_result: "No simulation result yet.", nothing: "Nothing to undo.", draw_min: "At least 3 points are needed.",
    need_name: "Enter a name.", api_key: "API key (X-API-Key)", ok: "OK", yes: "Yes", no: "Cancel", overlap_of: "overlap", sel_one: "Select exactly one region.", saved: "Saved", imported: "Scenario imported",
    pick_two: "Tick 2 to 4 scenarios to compare.", no_active: "No active scenario: create one first.", world: "World", displaced: "people displaced", gdp: "World GDP", warm: "Largest warming",
    cool: "Largest cooling", biodiv: "Largest biodiversity loss", zones: "regions changed climate zone", biomes: "regions changed biome", level: "Level", overall: "Overall", affected: "Most affected",
    clusters: "Region groups", anomalies: "Anomalies", links: "Relations between factors", confidence: "Confidence", unverified: "Numbers that could not be verified", source: "Source", emulator_off: "Emulator not ready",
    area: "Area", pop: "Population", elev: "Elevation", terrain: "Terrain", climate: "Climate", cont: "Continent", type: "Type", month: "Month", temp: "Temperature (°C)", precip: "Precipitation (mm)",
    base: "original", scen: "scenario", years: "years", runs: "runs", changed_regions: "regions changed", no_scen: "No scenarios yet.", missing: "No simulation result yet for", stale_for: "Outdated results for", net: "Net benefit",
    pos: "positive", neg: "negative", mixed: "mixed", neutral: "neutral", negligible: "negligible", minor: "minor", moderate: "moderate", severe: "severe", chosen: "pick", predicted: "Prediction", range: "10-90% range",
  },
};
const t = (k) => (I18N[S.lang] && I18N[S.lang][k]) || I18N.en[k] || k;
function applyI18n() {
  $$("[data-i18n]").forEach((n) => { n.textContent = t(n.dataset.i18n); });
  $$("[data-i18n-ph]").forEach((n) => { n.placeholder = t(n.dataset.i18nPh); });
  $$("[data-i18n-title]").forEach((n) => { n.title = t(n.dataset.i18nTitle); });
  document.documentElement.lang = S.lang;
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------
const S = {
  lang: "en", apiKey: sessionStorage.getItem("ws.key") || "", cfg: null,
  regions: [], byId: new Map(), meta: new Map(), continents: null, selected: new Set(), last: null, changed: new Set(),
  mode: "select", pending: null, draw: { points: [] }, result: null, baseline: null, stale: false, metric: "climate.temperature_c", source: "delta",
  scale: null, scenarios: [], active: null, originalFC: null,
};
const POLICIES = ["ask_user", "keep_moved", "keep_original", "merge", "reject"];

// ---------------------------------------------------------------------------------------------
// UI primitives: toast, dialog, plot
// ---------------------------------------------------------------------------------------------
function toast(msg, kind = "") {
  const n = document.createElement("div");
  n.className = "toast " + kind; n.textContent = msg; E("toasts").appendChild(n);
  setTimeout(() => n.remove(), kind === "error" ? 8000 : 4000);
}
function dialog(title, body, buttons) {
  return new Promise((resolve) => {
    const dlg = E("dlg"); E("dlg-title").textContent = title;
    const bodyBox = E("dlg-body"); bodyBox.innerHTML = ""; if (typeof body === "string") bodyBox.textContent = body; else bodyBox.appendChild(body);
    const bar = E("dlg-buttons"); bar.innerHTML = "";
    let settled = false; const done = (v) => { if (!settled) { settled = true; dlg.close(); resolve(v); } };
    buttons.forEach((b) => { const btn = document.createElement("button"); btn.textContent = b.label; if (b.primary) btn.className = "primary"; btn.onclick = () => done(b.value); bar.appendChild(btn); });
    dlg.oncancel = () => done(null); dlg.showModal();
  });
}
const confirmDialog = async (title, msg) => (await dialog(title, msg, [{ label: t("no"), value: false }, { label: t("yes"), value: true, primary: true }])) === true;
async function promptDialog(title, label, value = "") {
  const input = document.createElement("input"); input.value = value; input.placeholder = label;
  const v = await dialog(title, input, [{ label: t("no"), value: null }, { label: t("ok"), value: "ok", primary: true }]);
  return v === "ok" ? input.value : null;
}
function plot(id, traces, layout = {}) {
  const box = E(id);
  if (!window.Plotly) { box.textContent = "Plotly not loaded"; return; }
  const base = { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: "#e6ecf5", size: 11 }, margin: { l: 46, r: 46, t: 28, b: 34 }, legend: { orientation: "h", y: -0.25 }, height: 260 };
  Plotly.react(box, traces, { ...base, ...layout }, { displayModeBar: false, responsive: true });
}

// ---------------------------------------------------------------------------------------------
// API client
// ---------------------------------------------------------------------------------------------
async function api(path, { method = "GET", body, form, quiet = false, raw = false, retry = true } = {}) {
  const headers = {}; if (S.apiKey) headers["X-API-Key"] = S.apiKey;
  let payload; if (form) payload = form; else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload, cache: method === "GET" ? "no-cache" : "default" });
  if (raw) return r;
  const text = await r.text(); let data = null; try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (r.status === 401 && retry) { const key = await promptDialog(t("api_key"), "X-API-Key"); if (key) { S.apiKey = key; sessionStorage.setItem("ws.key", key); return api(path, { method, body, form, quiet, raw, retry: false }); } }
  if (!r.ok) {
    const err = new Error((data && (data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)))) || r.statusText);
    err.status = r.status; err.data = data; if (!quiet) toast(err.message, "error"); throw err;
  }
  return data;
}

// ---------------------------------------------------------------------------------------------
// Colour scales
// ---------------------------------------------------------------------------------------------
const SEQ = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
const DIV = [[33, 102, 172], [146, 197, 222], [247, 247, 247], [244, 165, 130], [178, 24, 43]];
const CONTINENT_COLORS = { Africa: "#e0a458", Asia: "#d96c75", Europe: "#6c8ee0", "North America": "#6cc08b", "South America": "#b57edc", Oceania: "#4fc3c7", Antarctica: "#d5dde8" };
function ramp(stops, x) {
  const p = clamp(x, 0, 1) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i;
  return stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
}
function makeScale(values, diverging) {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b); if (!v.length) return null;
  const q = (p) => v[Math.min(v.length - 1, Math.floor(p * (v.length - 1)))];
  if (diverging) {
    const m = Math.max(Math.abs(q(0.02)), Math.abs(q(0.98))) || Math.max(Math.abs(v[0]), Math.abs(v[v.length - 1]), 1e-9);
    return { min: -m, max: m, diverging, fn: (x) => ramp(DIV, (x + m) / (2 * m)) };
  }
  const lo = q(0.02), hi = q(0.98) > lo ? q(0.98) : lo + 1e-9;
  return { min: lo, max: hi, diverging, fn: (x) => ramp(SEQ, (x - lo) / (hi - lo)) };
}
const rgb = (c) => Cesium.Color.fromBytes(c[0], c[1], c[2], 255);

// ---------------------------------------------------------------------------------------------
// Globe
// ---------------------------------------------------------------------------------------------
const G = { viewer: null, src: {}, ents: new Map(), handler: null };
const OUTLINE = () => Cesium.Color.WHITE.withAlpha(0.55);

async function initGlobe() {
  const c = (S.cfg && S.cfg.cesium) || {}, token = c.ion_token || "";
  if (token) Cesium.Ion.defaultAccessToken = token;
  const opts = { baseLayerPicker: false, baseLayer: false, geocoder: false, homeButton: false, navigationHelpButton: false, animation: false, timeline: false, fullscreenButton: false, infoBox: false, selectionIndicator: false };
  if (token && c.terrain) opts.terrain = Cesium.Terrain.fromWorldTerrain();
  const viewer = new Cesium.Viewer("globe", opts); G.viewer = viewer;
  const provider = token && c.base_layer === "satellite" ? Cesium.createWorldImageryAsync() : Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII"));
  viewer.imageryLayers.add(Cesium.ImageryLayer.fromProviderAsync(provider));
  viewer.scene.globe.enableLighting = !!c.enable_lighting; E("layer-light").checked = !!c.enable_lighting;
  viewer.scene.skyAtmosphere.show = c.enable_atmosphere !== false; viewer.scene.globe.showGroundAtmosphere = c.enable_atmosphere !== false;
  for (const name of ["regions", "ghost", "lakes", "rivers", "plates", "cities", "draw"]) { const ds = new Cesium.CustomDataSource(name); viewer.dataSources.add(ds); G.src[name] = ds; }
  const cam = c.default_camera || {};
  viewer.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(cam.longitude ?? 20, cam.latitude ?? 10, cam.height_m ?? 2.2e7) });
  G.handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
  const T = Cesium.ScreenSpaceEventType.LEFT_CLICK, K = Cesium.KeyboardEventModifier;
  G.handler.setInputAction((m) => onGlobeClick(m, false), T);
  G.handler.setInputAction((m) => onGlobeClick(m, true), T, K.SHIFT);
  G.handler.setInputAction((m) => onGlobeClick(m, true), T, K.CTRL);
}
const ring = (coords) => Cesium.Cartesian3.fromDegreesArray(coords.flatMap((p) => [p[0], p[1]]));
const polygonsOf = (g) => (!g ? [] : g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : []);
const linesOf = (g) => (!g ? [] : g.type === "LineString" ? [g.coordinates] : g.type === "MultiLineString" ? g.coordinates : []);

function buildRegions(fc) {
  G.src.regions.entities.removeAll(); G.ents.clear(); S.meta.clear();
  for (const f of fc.features) {
    const rid = f.id, rec = { polys: [], lines: [] }; S.meta.set(rid, f.properties);
    for (const rings of polygonsOf(f.geometry)) {
      const holes = rings.slice(1).map((r) => new Cesium.PolygonHierarchy(ring(r)));
      const poly = G.src.regions.entities.add({ polygon: { hierarchy: new Cesium.PolygonHierarchy(ring(rings[0]), holes), material: Cesium.Color.GRAY.withAlpha(0.6) } });
      const line = G.src.regions.entities.add({ polyline: { positions: ring(rings[0]), width: 1.2, material: OUTLINE(), clampToGround: true } });
      poly.regionId = line.regionId = rid; rec.polys.push(poly); rec.lines.push(line);
    }
    G.ents.set(rid, rec);
  }
  recolor();
}
function regionColor(rid) {
  const p = S.meta.get(rid) || {};
  if (E("color-by").value === "metric" && S.result) {
    const v = metricValue(rid);
    if (v == null || !S.scale) return Cesium.Color.fromBytes(70, 76, 90, 255).withAlpha(0.55);
    if (S.scale.diverging && Math.abs(v) < 1e-9) return Cesium.Color.fromBytes(70, 76, 90, 255).withAlpha(0.55);
    return rgb(S.scale.fn(v)).withAlpha(0.8);
  }
  if (E("color-by").value === "changed") return S.changed.has(rid) ? Cesium.Color.fromCssColorString("#ff9f43").withAlpha(0.8) : Cesium.Color.fromBytes(70, 76, 90, 255).withAlpha(0.45);
  return Cesium.Color.fromCssColorString(CONTINENT_COLORS[p.continent] || "#8a94a8").withAlpha(0.6);
}
function recolor() {
  updateScale();
  for (const [rid, rec] of G.ents) {
    const sel = S.selected.has(rid), col = regionColor(rid);
    rec.polys.forEach((e) => { e.polygon.material = sel ? col.brighten(0.35, new Cesium.Color()) : col; });
    rec.lines.forEach((e) => { e.polyline.material = sel ? Cesium.Color.YELLOW : OUTLINE(); e.polyline.width = sel ? 3 : 1.2; });
  }
}
function updateScale() {
  const legend = E("legend");
  if (E("color-by").value !== "metric" || !S.result) { S.scale = null; legend.hidden = true; return; }
  S.scale = makeScale([...G.ents.keys()].map(metricValue).filter((v) => v != null), S.source === "delta");
  if (!S.scale) { legend.hidden = true; return; }
  legend.hidden = false;
  const ctx = E("legend-canvas").getContext("2d"), w = E("legend-canvas").width;
  for (let x = 0; x < w; x++) { const c = S.scale.fn(S.scale.min + (S.scale.max - S.scale.min) * (x / (w - 1))); ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(x, 0, 1, 12); }
  E("legend-min").textContent = fmt(S.scale.min); E("legend-max").textContent = fmt(S.scale.max); E("legend-title").textContent = S.metric.split(".")[1].replace(/_/g, " ");
}
function metricValue(rid) {
  const [mod, key] = S.metric.split("."); const src = S.source === "delta" ? S.result?.delta : S.source === "scenario" ? S.result?.scenario : S.baseline;
  const v = src?.[mod]?.[rid]?.[key]; return typeof v === "number" && Number.isFinite(v) ? v : null;
}
function lonLatAt(pos) {
  const cart = G.viewer.camera.pickEllipsoid(pos, G.viewer.scene.globe.ellipsoid); if (!cart) return null;
  const c = Cesium.Cartographic.fromCartesian(cart); return [Cesium.Math.toDegrees(c.longitude), Cesium.Math.toDegrees(c.latitude)];
}
function setMode(mode, hintKey, pending) {
  S.mode = mode; S.pending = pending || null; const hint = E("hint");
  hint.hidden = !hintKey; hint.textContent = hintKey ? t(hintKey) : ""; if (G.viewer) G.viewer.canvas.style.cursor = mode === "select" ? "" : "crosshair";
  if (mode !== "draw") { S.draw.points = []; G.src.draw?.entities.removeAll(); }
}
function onGlobeClick(movement, additive) {
  if (S.mode === "target") { const ll = lonLatAt(movement.position), cb = S.pending; if (ll) { setMode("select"); cb(ll); } return; }
  if (S.mode === "draw") { const ll = lonLatAt(movement.position); if (ll) { S.draw.points.push(ll); renderDraw(); } return; }
  const picked = G.viewer.scene.pick(movement.position), rid = picked && picked.id && picked.id.regionId;
  if (rid) selectRegion(rid, additive); else if (!additive) clearSelection();
}
function renderDraw() {
  const ents = G.src.draw.entities, pts = S.draw.points; ents.removeAll();
  pts.forEach((p) => ents.add({ position: Cesium.Cartesian3.fromDegrees(p[0], p[1]), point: { pixelSize: 8, color: Cesium.Color.YELLOW } }));
  if (pts.length >= 2) ents.add({ polyline: { positions: ring(pts.concat([pts[0]])), width: 3, material: Cesium.Color.YELLOW, clampToGround: true } });
}
function flyToRegion(rid) {
  const r = S.byId.get(rid); if (!r || !r.centroid || r.centroid[0] == null) return;
  const h = clamp(Math.sqrt(r.area_km2 || 1e4) * 3000, 1.5e6, 2.2e7);
  G.viewer.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(r.centroid[0], r.centroid[1], h), duration: 1.4 });
}

// optional layers -----------------------------------------------------------------------------
async function loadCities() {
  const ds = G.src.cities; ds.entities.removeAll(); ds.show = E("layer-cities").checked; if (!ds.show) return;
  const fc = await api("/api/geojson?types=city", { quiet: true });
  for (const f of fc.features) {
    if (!f.geometry) continue; const cap = f.properties.properties && f.properties.properties.is_capital;
    const e = ds.entities.add({ position: Cesium.Cartesian3.fromDegrees(f.geometry.coordinates[0], f.geometry.coordinates[1]), point: { pixelSize: cap ? 6 : 4, color: Cesium.Color.ORANGE, outlineColor: Cesium.Color.BLACK, outlineWidth: 1 },
      label: cap ? { text: f.properties.name, font: "11px sans-serif", fillColor: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 2, style: Cesium.LabelStyle.FILL_AND_OUTLINE, pixelOffset: new Cesium.Cartesian2(0, -12), distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 7e6) } : undefined });
    e.regionId = f.id;
  }
}
async function loadLayer(name, color, filled) {
  const ds = G.src[name], on = E("layer-" + name).checked; ds.entities.removeAll(); ds.show = on; if (!on) return;
  const fc = await api("/api/layers/" + name, { quiet: true }).catch(() => null); if (!fc) { E("layer-" + name).checked = false; return; }
  for (const f of fc.features) {
    if (filled) polygonsOf(f.geometry).forEach((rg) => ds.entities.add({ polygon: { hierarchy: new Cesium.PolygonHierarchy(ring(rg[0])), material: color.withAlpha(0.6) } }));
    else linesOf(f.geometry).forEach((ln) => ds.entities.add({ polyline: { positions: ring(ln), width: 1.5, material: color, clampToGround: true } }));
  }
}
async function loadGhost() {
  const ds = G.src.ghost; ds.entities.removeAll(); ds.show = E("layer-ghost").checked; if (!ds.show || !S.changed.size) return;
  if (!S.originalFC) S.originalFC = await api("/api/geojson?types=country&original=true", { quiet: true });
  for (const f of S.originalFC.features) {
    if (!S.changed.has(f.id)) continue;
    polygonsOf(f.geometry).forEach((rg) => ds.entities.add({ polyline: { positions: ring(rg[0]), width: 2, clampToGround: true, material: new Cesium.PolylineDashMaterialProperty({ color: Cesium.Color.WHITE.withAlpha(0.9), dashLength: 14 }) } }));
  }
}

// ---------------------------------------------------------------------------------------------
// World state: loading, selection, region list and info
// ---------------------------------------------------------------------------------------------
async function refreshWorld() {
  const [fc, regions, diff, history] = await Promise.all([api("/api/geojson?types=country,custom"), api("/api/regions"), api("/api/diff"), api("/api/history")]);
  S.regions = regions; S.byId = new Map(regions.map((r) => [r.region_id, r]));
  S.changed = new Set(diff.filter((d) => d.status === "modified" || d.status === "added").map((d) => d.region_id));
  for (const id of [...S.selected]) if (!S.byId.has(id)) S.selected.delete(id);
  buildRegions(fc); renderRegionList(); renderHistory(history); updateSelectionUI();
  await Promise.all([loadCities(), loadLayer("rivers", Cesium.Color.DODGERBLUE, false), loadLayer("lakes", Cesium.Color.DODGERBLUE, true), loadLayer("plates", Cesium.Color.RED, false), loadGhost()]);
  if (S.result) markStale(true);
  await updateScenarioStatus();
}
function markStale(v) { S.stale = v; E("sim-banner").hidden = !v; }
function renderHistory(h) {
  E("history-list").innerHTML = h.slice(-30).reverse().map((r) => `<li>${esc(r.operation)} · ${esc((r.region_ids || []).slice(0, 3).join(", "))}${r.shift_km ? ` · ${fmt(r.shift_km)} km` : ""}</li>`).join("");
}
function renderRegionList() {
  const q = E("region-search").value.trim().toLowerCase(), type = E("region-type").value, cont = E("region-continent").value;
  const rows = S.regions.filter((r) => (type === "city" ? r.region_type === "city" : r.region_type !== "city") && (!cont || r.continent === cont) && (!q || (r.name || "").toLowerCase().includes(q) || r.region_id.toLowerCase() === q)).sort((a, b) => (a.name || "").localeCompare(b.name || "")).slice(0, 300);
  E("region-list").innerHTML = rows.map((r) => `<li data-rid="${esc(r.region_id)}" class="${S.selected.has(r.region_id) ? "sel" : ""}"><span>${esc(r.name)}</span><small>${esc(r.continent || r.region_type)} · ${fmt(r.population)}</small></li>`).join("");
}
function selectRegion(rid, additive) {
  if (!additive) S.selected.clear();
  if (additive && S.selected.has(rid)) S.selected.delete(rid); else S.selected.add(rid);
  S.last = rid; updateSelectionUI(); recolor(); showRegionInfo(rid);
}
function clearSelection() { S.selected.clear(); S.last = null; updateSelectionUI(); recolor(); }
function updateSelectionUI() {
  E("selection").innerHTML = [...S.selected].map((id) => `<span class="chip">${esc((S.byId.get(id) || {}).name || id)}<b data-del="${esc(id)}">×</b></span>`).join("");
  $$("#region-list li").forEach((li) => li.classList.toggle("sel", S.selected.has(li.dataset.rid)));
}
function needSelection(min = 1) { if (S.selected.size < min) { toast(t("select_first"), "warn"); return null; } return [...S.selected]; }
async function showRegionInfo(rid) {
  const box = E("region-info"); box.classList.remove("muted");
  const info = await api("/api/regions/" + encodeURIComponent(rid), { quiet: true }).catch(() => null); if (!info) return;
  const rows = [[t("type"), info.region_type], [t("cont"), info.continent], [t("area"), info.area_km2 != null ? fmt(info.area_km2) + " km²" : null], [t("pop"), fmt(info.population)], [t("elev"), info.elevation_mean_m != null ? Math.round(info.elevation_mean_m) + " m" : null], [t("terrain"), info.terrain], [t("climate"), info.climate]];
  let html = `<strong>${esc(info.name)}</strong> <span class="badge">${esc(rid)}</span><table>${rows.filter((r) => r[1] != null && r[1] !== "").map((r) => `<tr><td class="muted">${esc(r[0])}</td><td>${esc(r[1])}</td></tr>`).join("")}</table>`;
  box.innerHTML = html + `<div id="region-extra"></div><div id="chart-region" class="chart"></div>`;
  if (S.result && S.result.scenario.climate && S.result.scenario.climate[rid]) {
    const chain = await api(`/api/analysis/region/${encodeURIComponent(rid)}?run_id=${S.result.run_id}`, { quiet: true }).catch(() => null);
    if (chain && S.last === rid) E("region-extra").innerHTML = chain.chain.map((c) => `<div><b>${esc(c.module)}</b>: ${c.changes.map((x) => `${esc(x.metric.replace(/_/g, " "))} <span class="${cls(x.delta)}">${signed(x.delta)}</span>`).join(", ")}</div>`).join("");
    await ensureBaseline(); if (S.last === rid) plotRegionClimate(rid);
  }
}
async function ensureBaseline() {
  if (S.baseline || !S.result) return;
  const full = await api(`/api/results/${S.result.run_id}?include_baseline=true`, { quiet: true }).catch(() => null); if (full) S.baseline = full.baseline;
}
function plotRegionClimate(rid) {
  const sc = S.result.scenario.climate[rid], b = S.baseline && S.baseline.climate && S.baseline.climate[rid]; if (!sc || !b) return;
  const m = Array.from({ length: 12 }, (_, i) => i + 1);
  plot("chart-region", [
    { x: m, y: b.monthly_precipitation_mm, type: "bar", name: `${t("precip")} (${t("base")})`, yaxis: "y2", marker: { color: "rgba(120,140,170,.45)" } },
    { x: m, y: sc.monthly_precipitation_mm, type: "bar", name: `${t("precip")} (${t("scen")})`, yaxis: "y2", marker: { color: "rgba(77,163,255,.55)" } },
    { x: m, y: b.monthly_temperature_c, mode: "lines", name: `${t("temp")} (${t("base")})`, line: { dash: "dash", color: "#aab" } },
    { x: m, y: sc.monthly_temperature_c, mode: "lines+markers", name: `${t("temp")} (${t("scen")})`, line: { color: "#ff9f43" } }],
  { barmode: "group", xaxis: { title: t("month") }, yaxis: { title: "°C" }, yaxis2: { overlaying: "y", side: "right", title: "mm", showgrid: false } });
}

// ---------------------------------------------------------------------------------------------
// Modifications
// ---------------------------------------------------------------------------------------------
async function modify(path, body, method = "POST") {
  try {
    const res = await api(path, { method, body, quiet: true });
    toast(t("changed") + (res && res.autosaved ? " · " + t("saved") : ""), "ok"); await refreshWorld(); return res;
  } catch (e) {
    if (e.status === 409 && e.data && e.data.rejected) { toast(t("rejected"), "warn"); return null; }
    if (e.status === 409 && e.data && e.data.overlaps) {
      const box = document.createElement("div");
      box.innerHTML = `<p>${esc(t("overlap_msg"))}</p><ul>${e.data.overlaps.slice(0, 8).map((o) => `<li>${esc((S.byId.get(o.region_a) || {}).name || o.region_a)} ${esc(t("overlap_of"))} ${esc((S.byId.get(o.region_b) || {}).name || o.region_b)} · ${fmt(o.area_km2)} km²</li>`).join("")}</ul>`;
      const choice = await dialog(t("overlap_title"), box, [{ label: t("no"), value: null }, ...["keep_moved", "keep_original", "merge", "reject"].map((p) => ({ label: t({ keep_moved: "p_moved", keep_original: "p_orig", merge: "p_merge", reject: "p_reject" }[p]), value: p }))]);
      return choice ? modify(path, { ...body, overlap_policy: choice }, method) : null;
    }
    toast(e.message, "error"); return null;
  }
}
const policy = () => (E("policy").value === "ask_user" ? undefined : E("policy").value);
async function doRelocate() { const ids = needSelection(); if (ids) await modify("/api/modify/relocate", { region_ids: ids, lon: num("rel-lon"), lat: num("rel-lat"), rotation_deg: num("rel-rot"), move_children: E("rel-children").checked, overlap_policy: policy() }); }
async function doSimple(path, extra) { const ids = needSelection(); if (ids) await modify(path, { region_ids: ids, overlap_policy: policy(), ...extra }); }
async function doBuffer() { const ids = needSelection(); if (!ids) return; if (ids.length !== 1) return toast(t("sel_one"), "warn"); await modify("/api/modify/buffer", { region_id: ids[0], distance_km: num("buf-km"), overlap_policy: policy() }); }
async function doMerge() { const ids = needSelection(2); if (ids) await modify("/api/modify/merge", { region_ids: ids }); if (ids) clearSelection(); }
async function doRemove() {
  const ids = needSelection(); if (!ids || !(await confirmDialog(t("remove"), t("confirm_remove")))) return;
  for (const id of ids) { try { await api("/api/regions/" + encodeURIComponent(id), { method: "DELETE", quiet: true }); } catch (e) { toast(e.message, "error"); } }
  clearSelection(); toast(t("changed"), "ok"); await refreshWorld();
}
async function finishDraw() {
  const pts = S.draw.points; if (pts.length < 3) return toast(t("draw_min"), "warn");
  const name = E("new-name").value.trim(); if (!name) return toast(t("need_name"), "warn");
  const res = await modify("/api/regions", { name, geometry: { type: "Polygon", coordinates: [pts.concat([pts[0]])] }, population: num("new-pop"), elevation_mean_m: num("new-elev", 200), overlap_policy: policy() });
  if (res) setMode("select");
}
async function undoRedo(which) {
  try { const r = await api("/api/" + which, { method: "POST", quiet: true }); if (!r.committed) toast(t("nothing"), "warn"); else await refreshWorld(); } catch (e) { toast(e.message, "error"); }
}
async function doReset() {
  if (!(await confirmDialog(t("reset"), t("confirm_reset")))) return;
  await api("/api/reset", { method: "POST" }); clearSelection(); await refreshWorld(); await loadScenarios();
}

// ---------------------------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------------------------
async function runSimulation() {
  const btn = E("btn-run"), bar = E("sim-progress"), msg = E("sim-msg"); btn.disabled = true; bar.hidden = false; bar.value = 0; msg.textContent = t("running");
  try {
    const res = await api("/api/simulate", { method: "POST", body: { mode: E("sim-mode").value, horizon_years: num("sim-horizon", 20), scenario_id: S.active || undefined }, quiet: true });
    let result;
    if (res.job_id) {
      for (;;) {
        const st = await api("/api/jobs/" + res.job_id, { quiet: true }); bar.value = st.progress || 0; msg.textContent = `${t("running")} ${st.message || ""}`;
        if (st.status === "done") { result = await api(`/api/results/${st.result.run_id}`); break; }
        if (st.status === "failed" || st.status === "cancelled") throw new Error(st.error || st.status);
        await sleep(1000);
      }
    } else result = res.result;
    S.result = result; S.baseline = null; markStale(false); buildMetricOptions(); renderSummary(result); E("color-by").value = "metric"; recolor(); msg.textContent = t("done");
    await loadScenarios();
  } catch (e) { msg.textContent = ""; toast(e.message, "error"); } finally { btn.disabled = false; bar.hidden = true; }
}
function buildMetricOptions() {
  const sel = E("metric"), r = S.result; sel.innerHTML = ""; if (!r) return;
  for (const mod of r.modules) {
    const keys = new Set(); Object.values(r.delta[mod] || {}).slice(0, 80).forEach((rec) => Object.entries(rec).forEach(([k, v]) => { if (typeof v === "number" && !k.startsWith("_")) keys.add(k); }));
    if (!keys.size) continue; const g = document.createElement("optgroup"); g.label = mod;
    [...keys].sort().forEach((k) => { const o = document.createElement("option"); o.value = `${mod}.${k}`; o.textContent = k.replace(/_/g, " "); g.appendChild(o); }); sel.appendChild(g);
  }
  if ([...sel.options].some((o) => o.value === S.metric)) sel.value = S.metric; else { sel.selectedIndex = 0; S.metric = sel.value; }
}
function renderSummary(r) {
  const s = r.summary || {}, g = r.module_globals || {}, rows = [];
  const top = (title, list) => list && list.length ? `<div><b>${esc(title)}</b>: ${list.slice(0, 4).map((x) => `<a href="#" data-rid="${esc(x.region_id)}">${esc(x.name)}</a> ${signed(x.delta)}`).join(", ")}</div>` : "";
  rows.push(`<div class="muted">${esc(r.mode)} · ${r.horizon_years} ${esc(t("years"))} · ${fmt(r.runtime_s)} s · ${r.convergence && r.convergence.converged ? "✓" : "⚠"} ${r.convergence ? r.convergence.iterations : ""}</div>`);
  if (g.economy) rows.push(`<div><b>${esc(t("gdp"))}</b>: ${fmt(g.economy.world_gdp_musd * 1e6)} USD</div>`);
  if (g.population) rows.push(`<div><b>${esc(t("world"))}</b>: ${fmt(g.population.world_population_equilibrium)} · ${fmt(g.population.total_displaced)} ${esc(t("displaced"))}</div>`);
  rows.push(top(t("warm"), s.largest_warming), top(t("cool"), s.largest_cooling), top(t("biodiv"), s.largest_biodiversity_loss));
  rows.push(`<div class="muted">${s.regions_with_climate_zone_change || 0} ${esc(t("zones"))} · ${s.regions_with_biome_change || 0} ${esc(t("biomes"))}</div>`);
  if (s.energy_balance_model) rows.push(`<div class="muted">ΔT global ≈ ${signed(s.energy_balance_model.global_mean_change_c)} °C</div>`);
  (r.warnings || []).forEach((w) => rows.push(`<div class="muted">⚠ ${esc(w)}</div>`));
  E("sim-summary").innerHTML = `<div class="card">${rows.join("")}</div>`;
}
async function runTimeline() {
  const ids = needSelection(); if (!ids) return; const regions = ids.slice(0, 5), horizons = [1, 10, 50, 100];
  E("chart-timeline").textContent = t("running");
  try {
    const res = await api("/api/simulate/timeline", { method: "POST", body: { horizons, region_ids: regions, mode: "instant_analysis" }, quiet: true }); let out;
    for (;;) { const st = await api("/api/jobs/" + res.job_id, { quiet: true }); if (st.status === "done") { out = st.result.horizons; break; } if (st.status === "failed") throw new Error(st.error); await sleep(1000); }
    const [mod, key] = S.metric.split("."); const keys = Object.keys(out).sort((a, b) => a - b);
    plot("chart-timeline", regions.map((rid) => ({ x: keys.map(Number), y: keys.map((h) => (out[h].regions[mod] && out[h].regions[mod][rid] ? out[h].regions[mod][rid][key] : null)), mode: "lines+markers", name: (S.byId.get(rid) || {}).name || rid })),
      { xaxis: { title: t("years") }, yaxis: { title: key.replace(/_/g, " ") } });
  } catch (e) { E("chart-timeline").textContent = ""; toast(e.message, "error"); }
}

// ---------------------------------------------------------------------------------------------
// Insights: impact, explanation, instant prediction
// ---------------------------------------------------------------------------------------------
const DIR_COLOR = { positive: "#3ecf8e", negative: "#ff6b6b", mixed: "#f5b942", neutral: "#8fa0bd" };
async function showImpact() {
  if (!S.result) return toast(t("no_result"), "warn");
  const a = await api(`/api/analysis/impact?run_id=${S.result.run_id}`).catch(() => null); if (!a) return;
  const cats = Object.entries(a.categories);
  E("impact-overview").innerHTML = `<div class="card"><b>${esc(t("overall"))}</b>: <span class="badge">${esc(t(a.overall.level))}</span> <span class="badge" style="color:${DIR_COLOR[a.overall.direction]}">${esc(t(a.overall.direction === "positive" ? "pos" : a.overall.direction === "negative" ? "neg" : a.overall.direction))}</span> · ${esc(t("confidence"))}: ${esc(a.uncertainty.overall_confidence)}</div>`;
  plot("chart-impact", [{ type: "bar", orientation: "h", y: cats.map(([c]) => c), x: cats.map(([, i]) => i.severity), marker: { color: cats.map(([, i]) => DIR_COLOR[i.direction]) }, text: cats.map(([, i]) => t(i.level)), hovertemplate: "%{y}: %{x:.2f}<extra></extra>" }], { xaxis: { range: [0, 1], title: t("level") }, margin: { l: 90, r: 20, t: 10, b: 36 }, height: 230 });
  let html = cats.map(([c, i]) => `<details><summary><b>${esc(c)}</b> · ${esc(t(i.level))}</summary><table>${i.key_metrics.slice(0, 5).map((m) => `<tr><td>${esc(m.label)}</td><td class="num ${cls(m.change_for_severity)}">${signed(m.change_for_severity)}</td></tr>`).join("")}</table>${i.most_affected.length ? `<div class="muted">${esc(t("affected"))}: ${i.most_affected.slice(0, 4).map((r) => `<a href="#" data-rid="${esc(r.region_id)}">${esc(r.name)}</a>`).join(", ")}</div>` : ""}</details>`).join("");
  if (a.clusters.available) html += `<div class="card"><b>${esc(t("clusters"))}</b>${a.clusters.clusters.map((c) => `<div>${esc(c.profile)} · ${c.size} <span class="muted">(${esc(c.examples.slice(0, 3).join(", "))})</span></div>`).join("")}</div>`;
  if (a.anomalies.available) html += `<div class="card"><b>${esc(t("anomalies"))}</b>${a.anomalies.regions.slice(0, 5).map((r) => `<div><a href="#" data-rid="${esc(r.region_id)}">${esc(r.name)}</a></div>`).join("")}</div>`;
  if (a.dependencies.links.length) html += `<div class="card"><b>${esc(t("links"))}</b>${a.dependencies.links.slice(0, 5).map((l) => `<div>${esc(l.upstream)} → ${esc(l.downstream)} <span class="muted">ρ=${l.spearman.toFixed(2)}</span></div>`).join("")}</div>`;
  E("impact-details").innerHTML = html;
}
async function doExplain() {
  if (!S.result) return toast(t("no_result"), "warn"); const out = E("explain-out"); out.classList.add("muted"); out.textContent = t("running");
  const r = await api("/api/analysis/explain", { method: "POST", body: { run_id: S.result.run_id, question: E("explain-q").value.trim() || undefined, region_id: S.last || undefined, language: "en" } }).catch(() => null);
  if (!r) { out.textContent = ""; return; }
  out.classList.remove("muted");
  out.innerHTML = `<p>${esc(r.text)}</p><span class="badge">${esc(t("source"))}: ${esc(r.source)}${r.model ? " · " + esc(r.model) : ""}</span>${r.grounding && !r.grounding.grounded ? `<div class="banner">⚠ ${esc(t("unverified"))}: ${esc(r.grounding.unverified.join(", "))}</div>` : ""}${r.fallback_reason ? `<div class="muted">${esc(r.fallback_reason)}</div>` : ""}`;
}
function pickPrediction() {
  if (!S.result) return toast(t("no_result"), "warn"); if (!S.last) return toast(t("select_first"), "warn");
  const rid = S.last; setMode("target", "hint_pick", async ([lon, lat]) => {
    const out = E("predict-out"); out.textContent = t("running");
    try {
      const r = await api("/api/analysis/predict-relocation", { method: "POST", body: { run_id: S.result.run_id, region_id: rid, lon, lat }, quiet: true });
      out.innerHTML = `<div class="muted">${esc((S.byId.get(rid) || {}).name)} → ${lon.toFixed(1)}, ${lat.toFixed(1)}</div><table><tr><th>${esc(t("predicted"))}</th><th class="num">≈</th><th class="num">${esc(t("range"))}</th></tr>${Object.values(r.predictions).map((p) => `<tr><td>${esc(p.label)}${p.reliable ? "" : " ⚠"}</td><td class="num">${fmt(p.value)}</td><td class="num">${fmt(p.p10)} … ${fmt(p.p90)}</td></tr>`).join("")}</table>${r.extrapolation_warnings.length ? `<div class="banner">${esc(r.extrapolation_warnings[0])}</div>` : ""}<div class="muted">${esc(r.note)}</div>`;
    } catch (e) { out.innerHTML = `<div class="banner">${esc(t("emulator_off"))}: ${esc((e.data && e.data.emulator && e.data.emulator.status) || e.message)}</div>`; }
  });
}

// ---------------------------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------------------------
async function loadScenarios() { S.scenarios = await api("/api/scenarios", { quiet: true }).catch(() => []); renderScenarios(); await updateScenarioStatus(); }
async function updateScenarioStatus() {
  const st = await api("/api/scenarios/status", { quiet: true }).catch(() => null); if (!st) return; S.active = st.active_scenario;
  const sc = S.scenarios.find((s) => s.scenario_id === S.active), pill = E("pill-scenario");
  pill.textContent = S.active ? `📁 ${sc ? sc.name : S.active}${st.dirty ? " •" : ""}` : ""; pill.className = "pill" + (st.dirty ? " warn" : "");
  $$("#sc-list li").forEach((li) => li.classList.toggle("sel", li.dataset.sid === S.active));
}
function renderScenarios() {
  const ul = E("sc-list"); if (!S.scenarios.length) { ul.innerHTML = `<li class="muted">${esc(t("no_scen"))}</li>`; return; }
  ul.innerHTML = S.scenarios.map((s) => `<li data-sid="${esc(s.scenario_id)}" class="${s.scenario_id === S.active ? "sel" : ""}"><div class="row between"><label class="check"><input type="checkbox" data-cmp="${esc(s.scenario_id)}"> <b>${esc(s.name)}</b></label><small>${esc((s.updated_at || "").slice(0, 16).replace("T", " "))}</small></div>
    <small>${s.changed_regions} ${esc(t("changed_regions"))} · ${s.simulations} ${esc(t("runs"))}${s.tags && s.tags.length ? " · " + esc(s.tags.join(", ")) : ""}</small>
    <div class="sc-actions"><button class="small" data-act="load">Load</button><button class="small" data-act="dup">Copy</button><button class="small" data-act="json">JSON</button><button class="small" data-act="geojson">GeoJSON</button><button class="small" data-act="csv">CSV</button><button class="small danger" data-act="del">✕</button></div></li>`).join("");
}
async function createScenario(fromCurrent) {
  const name = E("sc-name").value.trim() || `Scenario ${new Date().toISOString().slice(0, 16).replace("T", " ")}`;
  const tags = E("sc-tags").value.split(",").map((x) => x.trim()).filter(Boolean);
  await api("/api/scenarios", { method: "POST", body: { name, description: E("sc-desc").value, tags, from_current: fromCurrent } });
  E("sc-name").value = ""; await refreshWorld(); await loadScenarios(); toast(t("saved"), "ok");
}
async function scenarioAction(sid, act) {
  if (act === "load") { if (!(await confirmDialog("Load", t("confirm_load")))) return; await api(`/api/scenarios/${sid}/load`, { method: "POST" }); clearSelection(); await refreshWorld(); await loadScenarios(); }
  else if (act === "dup") { await api(`/api/scenarios/${sid}/duplicate`, { method: "POST" }); await loadScenarios(); }
  else if (act === "del") { if (await confirmDialog(t("delete_sc"), "")) { await api(`/api/scenarios/${sid}`, { method: "DELETE" }); await loadScenarios(); } }
  else await download(`/api/scenarios/${sid}/export?fmt=${act}`, `scenario.${act === "json" ? "json" : act}`);
}
async function download(url, fallback) {
  const r = await api(url, { raw: true }); if (!r.ok) return toast(r.statusText, "error");
  const blob = await r.blob(), m = /filename="([^"]+)"/.exec(r.headers.get("content-disposition") || ""), a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = m ? m[1] : fallback; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
async function compareScenarios() {
  const ids = $$("#sc-list input[data-cmp]:checked").map((c) => c.dataset.cmp); if (ids.length < 2 || ids.length > 4) return toast(t("pick_two"), "warn");
  const c = await api("/api/scenarios/compare", { method: "POST", body: { scenario_ids: ids } }).catch(() => null); if (!c) return;
  let html = `<div class="card"><table><tr><th></th><th class="num">${esc(t("changed_regions"))}</th><th class="num">ops</th></tr>${c.scenarios.map((s) => `<tr><td>${esc(s.name)}</td><td class="num">${s.changed_regions}</td><td class="num">${s.transformations}</td></tr>`).join("")}</table>`;
  if (c.missing_results.length) html += `<div class="muted">${esc(t("missing"))}: ${esc(c.missing_results.join(", "))}</div>`;
  if (c.stale_results.length) html += `<div class="muted">${esc(t("stale_for"))}: ${esc(c.stale_results.join(", "))}</div>`;
  html += c.largest_position_differences.slice(0, 5).map((d) => `<div><a href="#" data-rid="${esc(d.region_id)}">${esc(d.name)}</a> Δ ${fmt(d.max_position_difference_km)} km</div>`).join("") + `</div>`;
  E("compare-out").innerHTML = html;
  const r = c.impact_comparison && c.impact_comparison.ranking_by_net_benefit;
  if (r) plot("chart-compare", [{ type: "bar", x: r.map((x) => x.scenario), y: r.map((x) => x.net_benefit), marker: { color: r.map((x) => DIR_COLOR[x.direction] || "#8fa0bd") } }], { yaxis: { title: t("net") }, height: 240 }); else E("chart-compare").innerHTML = "";
}
async function importScenario(file) {
  if (!file) return; const form = new FormData(); form.append("file", file, file.name);
  await api("/api/scenarios/import", { method: "POST", form }); toast(t("imported"), "ok"); await loadScenarios(); E("sc-import").value = "";
}

// ---------------------------------------------------------------------------------------------
// Wiring and start-up
// ---------------------------------------------------------------------------------------------
function bindUI() {
  $$("#tabs button").forEach((b) => (b.onclick = () => { $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b)); $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + b.dataset.tab)); }));
  
  E("btn-key").onclick = async () => { const k = await promptDialog(t("api_key"), "X-API-Key", S.apiKey); if (k !== null) { S.apiKey = k; sessionStorage.setItem("ws.key", k); } };
  E("btn-undo").onclick = () => undoRedo("undo"); E("btn-redo").onclick = () => undoRedo("redo"); E("btn-reset").onclick = doReset;
  E("region-search").oninput = renderRegionList; E("region-type").onchange = renderRegionList; E("region-continent").onchange = renderRegionList; E("color-by").onchange = recolor;
  E("region-list").onclick = (e) => { const li = e.target.closest("li[data-rid]"); if (li) { selectRegion(li.dataset.rid, e.shiftKey || e.ctrlKey || e.metaKey); flyToRegion(li.dataset.rid); } };
  document.body.addEventListener("click", (e) => { const a = e.target.closest("a[data-rid]"); if (a) { e.preventDefault(); selectRegion(a.dataset.rid, false); flyToRegion(a.dataset.rid); } });
  E("selection").onclick = (e) => { const id = e.target.dataset && e.target.dataset.del; if (id) { S.selected.delete(id); updateSelectionUI(); recolor(); } };
  E("sel-clear").onclick = clearSelection;
  E("sel-add-continent").onclick = async () => {
    const name = E("sel-continent").value; if (!name) return; if (!S.continents) S.continents = await api("/api/continents");
    (S.continents[name] || []).forEach((id) => S.selected.add(id)); updateSelectionUI(); recolor();
  };
  for (const name of ["cities"]) E("layer-" + name).onchange = loadCities;
  E("layer-rivers").onchange = () => loadLayer("rivers", Cesium.Color.DODGERBLUE, false); E("layer-lakes").onchange = () => loadLayer("lakes", Cesium.Color.DODGERBLUE, true);
  E("layer-plates").onchange = () => loadLayer("plates", Cesium.Color.RED, false); E("layer-ghost").onchange = loadGhost;
  E("layer-light").onchange = (e) => { G.viewer.scene.globe.enableLighting = e.target.checked; };
  E("btn-pick-target").onclick = () => setMode("target", "hint_pick", ([lon, lat]) => { E("rel-lon").value = lon.toFixed(2); E("rel-lat").value = lat.toFixed(2); });
  E("btn-relocate").onclick = doRelocate;
  E("btn-rotate").onclick = () => doSimple("/api/modify/rotate", { degrees: num("rot-deg") });
  E("btn-resize").onclick = () => doSimple("/api/modify/resize", { scale: num("scale", 1) });
  E("btn-terrain").onclick = () => { const ids = needSelection(); if (ids) modify("/api/modify/terrain", { region_ids: ids, elevation_offset_m: num("terr-off"), elevation_scale: num("terr-scale", 1) }); };
  E("btn-buffer").onclick = doBuffer; E("btn-merge").onclick = doMerge; E("btn-remove").onclick = doRemove;
  E("btn-draw").onclick = () => setMode("draw", "hint_draw"); E("btn-draw-finish").onclick = finishDraw; E("btn-draw-cancel").onclick = () => setMode("select");
  E("btn-run").onclick = runSimulation; E("btn-timeline").onclick = runTimeline;
  E("metric").onchange = (e) => { S.metric = e.target.value; recolor(); };
  E("metric-source").onchange = async (e) => { S.source = e.target.value; if (S.source === "baseline") await ensureBaseline(); recolor(); };
  E("btn-impact").onclick = showImpact; E("btn-explain").onclick = doExplain; E("btn-predict").onclick = pickPrediction;
  E("btn-sc-create").onclick = () => createScenario(false); E("btn-sc-create-current").onclick = () => createScenario(true);
  E("btn-sc-save").onclick = async () => { if (!S.active) return toast(t("no_active"), "warn"); await api(`/api/scenarios/${S.active}/save`, { method: "POST" }); toast(t("saved"), "ok"); await loadScenarios(); };
  E("btn-sc-compare").onclick = compareScenarios; E("sc-import").onchange = (e) => importScenario(e.target.files[0]);
  E("sc-list").onclick = (e) => { const b = e.target.closest("button[data-act]"); if (b) scenarioAction(b.closest("li").dataset.sid, b.dataset.act); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMode("select"); });
}
async function waitReady() {
  for (;;) {
    const r = await fetch("/api/health", { cache: "no-cache" }).catch(() => null); const h = r ? await r.json().catch(() => null) : null;
    if (h && h.status === "ready") return h;
    if (h && h.status === "error") throw new Error(h.error || t("server_err"));
    E("loading-msg").textContent = t("loading_earth"); await sleep(1500);
  }
}
async function pollHealth() {
  const r = await fetch("/api/health", { cache: "no-cache" }).catch(() => null), h = r ? await r.json().catch(() => null) : null, pill = E("pill-server");
  pill.textContent = h ? `● ${h.status === "ready" ? t("online") : h.status === "loading" ? t("loading") : h.status}` : "● offline"; pill.className = "pill " + (h && h.status === "ready" ? "ok" : "bad");
  const ai = E("pill-ai"); ai.textContent = h && h.ai ? `AI: ${h.ai.enabled ? (h.ai.ollama_enabled ? h.ai.model : "ML") : "off"}` : ""; ai.className = "pill";
}
async function boot() {
  applyI18n(); bindUI();
  try {
    if (!window.Cesium) throw new Error(t("no_cesium"));
    await waitReady(); S.cfg = await api("/api/config"); await initGlobe();
    const conts = await api("/api/continents"); S.continents = conts;
    ["region-continent", "sel-continent"].forEach((id) => Object.keys(conts).sort().forEach((c) => { const o = document.createElement("option"); o.value = o.textContent = c; E(id).appendChild(o); }));
    await refreshWorld(); await loadScenarios(); await pollHealth(); setInterval(pollHealth, 20000); E("loading").classList.add("done");
  } catch (e) { E("loading-msg").textContent = e.message; E("loading").querySelector(".spinner").style.display = "none"; console.error(e); }
}
window.WS = { S, G, api, refreshWorld };   // handy for debugging in the browser console
boot();
})();