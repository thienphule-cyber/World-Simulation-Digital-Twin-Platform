# World Simulator

**Interactive Earth digital twin and world scenario platform.**

A what-if sandbox for planet Earth. Pick a country or a whole continent (or draw a new landmass), move, rotate and
resize it anywhere on a 3D globe, and watch how climate, oceans, water, ecosystems, population, infrastructure,
economy and geopolitics respond. Every result carries its assumptions, resolution, uncertainty and confidence level,
so observations, computations and predictions are never confused.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
URL: https://world-simulator-8tb0.onrender.com
> **Scope.** This is an educational and exploratory tool built on idealised, parameterised models. It is **not** a
> general circulation model and its output must not be read as a forecast. See [Limitations](#limitations).

## Features

- **3D globe** (CesiumJS): countries, cities, rivers, lakes, optional plate boundaries, before/after outlines of moved
  regions, choropleth maps of any simulation metric.
- **Geographic modification**: rigid relocation on the sphere (shape and area preserved), rotation, resizing, coastline
  growth/shrinkage, terrain edits, new landmasses drawn on the globe, merge/split/remove, undo/redo, reset to Earth.
- **Overlap handling**: moving a region onto others never silently overwrites data. You choose: keep the moved region,
  keep the existing regions, keep a shared zone, or reject the change.
- **Coupled simulation** of nine modules (climate and atmosphere, ocean, hydrology, geology, ecosystem, population,
  infrastructure, economy, geopolitics) with feedback loops, run on the original Earth and on the modified world so
  model bias cancels in the comparison.
- **Three modes**: instant analysis, scientific simulation (energy-balance climate model + Monte-Carlo uncertainty),
  AI prediction (scientific run + machine learning + optional LLM narrative).
- **Time axis**: results after 1, 10, 50 or 100 years, with module-specific response times and reliable-horizon limits.
- **Impact analysis**: severity and direction per category, most affected regions, dependency analysis, clusters,
  anomalies, uncertainty report.
- **AI assistance**: scikit-learn emulator for instant what-if estimates; local LLM (Ollama) explanations whose numbers are
  checked against the computed facts, with a rule-based fallback.
- **Scenarios**: save only the difference from the original Earth, reload, duplicate, compare, import/export as
  JSON, GeoJSON or CSV; simulation history with stale-result detection.

## How it works

```
Browser (CesiumJS + Plotly)
        │  REST / JSON
FastAPI  backend/main.py
 ├─ geographic.py   shared world state, transformations, validation, data loading
 ├─ simulation.py   climate · ocean · hydrology · geology · ecosystem, coupled engine, background jobs
 ├─ society.py      population · infrastructure · economy · geopolitics
 ├─ analysis.py     impact analysis, statistics, ML, Ollama narratives
 └─ scenarios.py    scenario storage (local JSON or S3-compatible), comparison, import/export
```

Dependency chain (arrows ⇄ are feedback loops resolved by iteration until convergence):

```
geographic → climate ⇄ ocean → hydrology → geology ⇄ ecosystem → population ⇄ economy → infrastructure → geopolitics
```

| Mode | What it does | Typical time |
|---|---|---|
| `instant_analysis` | Fast analytic climatology and heuristic estimates | a few seconds |
| `scientific_simulation` | Adds a 1-D energy-balance climate model (ice-albedo feedback) and Monte-Carlo uncertainty ranges | ~10-15 s, background job |
| `ai_prediction` | Scientific run, then ML clustering/anomalies/emulator and an optional LLM narrative | background job |

Heavy runs never block an HTTP request: the API answers `202` with a job id that the frontend polls.

## Getting started

### Prerequisites

- Python **3.12**
- Internet access (Earth data is downloaded on start-up; the frontend loads CesiumJS and Plotly from CDNs)
- Optional: [Ollama](https://ollama.com) for natural-language explanations, a free [Cesium ion](https://ion.cesium.com)
  token for satellite imagery and 3D terrain

### Install

```bash
git clone https://github.com/<your-username>/world-simulator.git
cd world-simulator
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install --only-binary :all: -r requirements.txt
```

`--only-binary :all:` makes pip use pre-built wheels, which avoids compiling GDAL-based packages (rasterio, fiona).
On older macOS versions this is the easiest way to get a working GIS stack.

The current code does not use `torch`, `dask` or `mesa`; if they are listed in your `requirements.txt` you can remove
them to shrink the install. Object storage (see below) additionally needs `pip install boto3`.

### Configure

Create a `.env` file in the project root (never commit it). Everything is optional for a first local run:

```bash
APP_ENV=development
PORT=8000
CESIUM_ION_TOKEN=
ANALYSIS_AI_ENABLED=false
OLLAMA_ENABLED=false
```

Make sure `config/settings.json` enables the modules you want under `simulation.modules` (all nine are enabled in the
reference configuration).

### Run

```bash
./start.sh      # background server on the first free port from 8000, opens the browser
./stop.sh       # stop it
```

or in the foreground, with auto-reload for development:

```bash
uvicorn backend.main:app --reload
```

Open `http://localhost:8000` (the page shows a loading screen for 10-30 s while Earth data downloads) and
`http://localhost:8000/docs` for the interactive API documentation. Logs of the background server are in
`.run/server.log`.

### First steps in the UI

1. Click a country on the globe (Shift/Ctrl-click to select several).
2. **Modify** tab: *Pick on globe* to choose a target point, then *Apply*. Resolve overlaps when asked.
3. **Simulate** tab: *Run simulation*. The map is coloured by the selected metric (change vs original, scenario value
   or original value).
4. **Insights** tab: *Analyse impact*, ask for an explanation, or try the instant what-if emulator.
5. **Scenarios** tab: create, save, compare and export your worlds.

The same actions via the API:

```bash
curl -X POST localhost:8000/api/modify/relocate -H 'Content-Type: application/json' \
  -d '{"region_ids": ["AUS"], "lon": 10, "lat": 50, "overlap_policy": "keep_moved"}'

curl -X POST localhost:8000/api/simulate -H 'Content-Type: application/json' \
  -d '{"mode": "instant_analysis", "horizon_years": 20}'
```

## Configuration

### Environment variables (`.env`)

| Variable | Purpose |
|---|---|
| `APP_ENV` | `development` enables auto-reload in `python -m backend.main` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `SETTINGS_PATH` | Path of the settings file (default `config/settings.json`) |
| `HOST`, `PORT` | Bind address and preferred port (`start.sh` picks the first free port from `PORT`) |
| `WS_HOST` | Only for `start.sh`: bind address (default `127.0.0.1`; `0.0.0.0` exposes the server to your network) |
| `CORS_ALLOWED_ORIGINS` | Comma-separated list of allowed origins |
| `API_KEY` | If set, every POST/PUT/DELETE must send the header `X-API-Key` |
| `PRELOAD_EARTH` | `true` (default) loads Earth data at start-up |
| `FRONTEND_DIR` | Folder served at `/` (default `frontend`) |
| `CESIUM_ION_TOKEN` | Optional; enables satellite imagery and terrain when `base_layer` is `satellite` |
| `ANALYSIS_AI_ENABLED` | Master switch for the ML emulator and the LLM narrative |
| `ANALYSIS_LANGUAGE` | Default language of generated narratives (`en` or `vi`) |
| `OLLAMA_ENABLED`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Use a local or remote Ollama server (model must be installed: `ollama pull <model>`) |
| `OLLAMA_TIMEOUT_SECONDS`, `OLLAMA_TEMPERATURE`, `OLLAMA_NUM_CTX`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_API_KEY` | Fine tuning of the LLM calls |
| `OBJECT_STORAGE_ENDPOINT`, `_BUCKET`, `_ACCESS_KEY`, `_SECRET_KEY`, `_REGION` | S3-compatible storage for scenarios |
| `NASA_EARTHDATA_TOKEN`, `COPERNICUS_CDS_KEY`, `NOAA_API_TOKEN` | Reserved for data sources that are not wired in yet |

### `config/settings.json`

The main sections that the code reads: `geographic` (CRS, transform defaults, scale limits), `validation` (overlap
policy and tolerances), `data_sources.natural_earth` (URLs, optional extra layers), `http_client` and `cache`,
`simulation` (modes, per-module `enabled`/`depends_on`/`resolution_deg`, coupling iterations, background job policy),
`time` (horizons and reliable ranges per module), `uncertainty` (Monte-Carlo samples), `analysis.random_seed`,
`scenarios` (storage backend, limits, formats), `limits` (rate limit, number of compared scenarios) and
`frontend.cesium`. Other keys in the sample file (for example `server`, `logging`, `deployment`) are placeholders
that nothing reads yet.

To get seismic indices, add a plate-boundary dataset URL under `data_sources.natural_earth.datasets.plate_boundaries`;
the server then loads it at start-up as an optional layer.

## API overview

All endpoints live under `/api`; the full, interactive reference is served at `/docs`.

| Area | Examples |
|---|---|
| System | `GET /api/health`, `GET /api/config`, `POST /api/earth/load` |
| Geography (read) | `GET /api/regions`, `/api/geojson`, `/api/select`, `/api/layers/{name}`, `/api/validate`, `/api/diff` |
| Geography (modify) | `POST /api/modify/relocate`, `/rotate`, `/resize`, `/buffer`, `/terrain`, `/merge`; `POST /api/regions`; `POST /api/undo`, `/redo`, `/reset` |
| Simulation | `POST /api/simulate`, `/api/simulate/timeline`, `GET /api/jobs/{id}`, `GET /api/results/{run_id}` |
| Analysis | `GET /api/analysis/impact`, `/statistics`, `/region/{id}`; `POST /api/analysis/explain`, `/predict-relocation` |
| Scenarios | `GET/POST /api/scenarios`, `/{id}/save`, `/{id}/load`, `/{id}/duplicate`, `/compare`, `/import`, `/{id}/export` |

A modifying request that would overlap other regions answers `409` with the list of overlaps and the available
resolutions; nothing is changed until you choose one.

## Data sources and licences of third-party material

| Source | Used for | Terms |
|---|---|---|
| [Natural Earth](https://www.naturalearthdata.com) | Country polygons, populated places, rivers, lakes; population and GDP attributes | Public domain |
| [CesiumJS](https://cesium.com/platform/cesiumjs/) | 3D globe; bundled Natural Earth II imagery | Apache 2.0 |
| Cesium ion (optional) | Satellite imagery, world terrain | Cesium ion terms of service |
| [Plotly.js](https://plotly.com/javascript/) | Charts | MIT |
| Tectonic plate boundaries (optional) | Seismic hazard index | Check the licence of the dataset you configure |

OpenStreetMap, NASA Earthdata, Copernicus, WorldPop, World Bank and NOAA appear in the sample settings as planned
sources but are **not used by the code yet**. When you add one, respect its licence and usage limits.

## Limitations

- **Not a climate model.** Temperature and precipitation come from an idealised zonal climatology modified by elevation,
  continentality and coastal currents. There is no monsoon dynamics, ENSO, jet stream or rain-shadow physics.
- **Terrain is coarse.** Without an elevation raster every region uses a global default mean elevation. A GeoTIFF can be
  attached through `TerrainModel`, but no DEM is downloaded automatically.
- **Plate tectonics stay fixed in space.** A relocated country inherits the seismic setting of its new position.
- **Socio-economic models are stylised** (carrying-capacity scaling, sector factors, gravity trade). Population and GDP
  start from Natural Earth estimates; results are ratios against that baseline, not forecasts.
- **Confidence is capped at `medium`** for parametric models, and drops to `low` beyond a module's reliable horizon
  or when optional data layers are missing.
- **LLM output is interpretation, not computation.** Numbers in generated text are checked against the facts and
  flagged when they cannot be found. Small local models can still misread the facts.
- **One shared world per server process.** There is no user login and no per-user isolation. Use `API_KEY` for a minimal
  guard and do not expose the server publicly without adding real authentication.
- **No automated test suite yet.** The modules were exercised with ad-hoc scripts; the browser UI has been tested only
  partially.

## Deployment notes

- Run **one worker** (the world state lives in memory).
- Scenario files on a temporary filesystem (for example Render's free tier) disappear on restart. Set
  `scenarios.storage_backend` to `object_storage`, install `boto3` and fill `OBJECT_STORAGE_*`; the server refuses to
  fall back silently to local files.
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1`.
- Earth data is downloaded on every start (10-30 s). The unsaved current world is lost on restart; saved scenarios are not.
- Ollama needs a machine with enough RAM for the model. Hosted free tiers cannot run it: set `OLLAMA_ENABLED=false`
  (the rule-based narrative is used) or point `OLLAMA_BASE_URL` at another machine.
- A `render.yaml` is not included yet.

## Project structure

```
world-simulator/
├── backend/
│   ├── main.py          FastAPI app, middleware, endpoints
│   ├── geographic.py    world state, transformations, validation, data access
│   ├── simulation.py    natural-environment modules, coupled engine, jobs
│   ├── society.py       population, infrastructure, economy, geopolitics
│   ├── analysis.py      impact analysis, ML, Ollama integration
│   └── scenarios.py     scenario manager and storage backends
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── main.js
├── config/
│   └── settings.json
├── start.sh / stop.sh   run the server in the background
├── requirements.txt
├── .gitignore
├── LICENSE.md
└── README.md
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Page stays on the loading screen | Open `.run/server.log`; the server needs internet to download Earth data. Check the browser's Network tab for blocked CDN scripts. |
| `rasterio`/`fiona` fails to build | Use `pip install --only-binary :all: -r requirements.txt`; do not install GDAL with Homebrew on old macOS versions. |
| Port already in use | `./start.sh` picks the next free port automatically; or pass `--port N`. |
| `Model '...' not found` from Ollama | Run `ollama list` and set `OLLAMA_MODEL` to an installed model name (for example `llama3.1:latest`). |
| Simulation returns 422 | The world failed validation (see the `validation` field in the response); undo the last change or reset. |

## Roadmap

- Download and use a real digital elevation model, plus World Bank / WorldPop indicators
- `render.yaml` and a one-click deployment recipe
- Authentication and per-user worlds
- Automated tests (unit tests for the models, API tests, browser tests)
- More hazard layers (volcanoes, storm tracks) and finer regional resolution

## License

Released under the MIT License, see [LICENSE.md](LICENSE.md). Third-party data and libraries keep their own terms
(see above).
