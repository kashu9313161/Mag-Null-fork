# MAG_NULL

Passive (receive-only) RF drone detection and classification with a 3D operator
console. Work in progress, built phase by phase. See `CLAUDE.md` for the roadmap.

## Run the live demo (Phase 4)

The backend simulates RF (two illustrative frequency hoppers and an illustrative
microwave oven), runs the spectrogram -> CA-CFAR -> burst pipeline, and streams
frames at about 10 Hz over a WebSocket. The browser console shows a 3D globe,
the live spectrum, a waterfall and the detected bursts.

Backend (from the repo root, in the activated `.venv`):

```powershell
pip install -e .
uvicorn magnull.api.app:app --reload --port 8765
```

Frontend (second terminal; needs Node.js):

```powershell
cd ui; npm install; npm run dev
```

Then open http://localhost:5173. The Vite dev server proxies `/ws`, `/config`
and `/health` to the backend on port 8765 (not 8000, which other local
servers often use).

Notes:

- **Simulated drone.** The drone on the globe is `sim_truth_position`: simulator
  ground truth drawn for orientation. It is not detected or located by the RF
  pipeline.
- **Slow motion.** Python cannot process 20 MS/s live, so each 100 ms frame
  covers 2.5 ms of simulated signal (`signal_s_per_frame` in `/config`).
- **Sensor site.** Defaults to New Delhi (28.6139, 77.2090). Override it with
  `MAGNULL_SITE_LAT`, `MAGNULL_SITE_LON` and `MAGNULL_SITE_ALT`.
- **Map.** No Cesium ion account is needed: the default is OpenStreetMap imagery
  on a smooth ellipsoid. To add Cesium World Terrain and OSM 3D buildings, copy
  `ui/.env.example` to `ui/.env` and set `VITE_CESIUM_ION_TOKEN` (`ui/.env` is
  gitignored).

API: `GET /health`, `GET /config`, `WS /ws/live`. Interactive docs are at
http://localhost:8765/docs.

## Tests

```powershell
pytest -v
```
