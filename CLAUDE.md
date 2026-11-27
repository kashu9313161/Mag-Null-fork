# MAG_NULL — rules for Claude Code

## What this is
A passive (receive-only) RF drone detection and classification system with a 3D
operator console. It is the owner's flagship portfolio project for drone / C-UAS /
AI engineer roles. The owner (Keshav) is relearning the domain while building, and
must be able to explain every module in an interview. Clarity beats cleverness.

## Non-negotiable rules
1. **No ground-truth leakage.** Each pipeline stage consumes only the output of the
   previous stage. Simulators return ground truth separately (e.g. `iq, hops = ...`);
   only tests and evaluation code may read it. Never pass labels or simulator state
   into detection, feature extraction, or classification. (The legacy v1 classifier
   was handed the true protocol — never repeat this.)
2. **Every module ships with pytest tests.** Measurement and detection tests compare
   against simulator ground truth with explicit tolerances.
3. **No invented numbers.** Don't put metrics in docs, README, or comments unless they
   were produced by code in this repo. State how each metric was computed.
4. **ML evaluation is grouped by recording/session** (leave-one-recording-out or
   grouped k-fold). Never random-split segments cut from the same recording.
5. **Protocol parameters are unverified unless sourced.** Hop rates, channel counts,
   and bandwidths need a cited source in a code comment; otherwise label the preset
   "illustrative".
6. **No empty stub files or folders.** Only create what is implemented.
7. **One phase per session.** Propose a short plan before writing code. At the end,
   stop, summarise, and do not start the next phase unasked.
8. **Teach as you go.** End every task with: a plain-language explanation of what was
   built and why, and 3–4 interview-check questions the owner should be able to answer.
9. **Awareness system only.** No transmit or jamming code, no weapon-style UI
   (no reticles or targeting language), never decode DJI DroneID payloads. Passive
   geolocation estimates (TDoA/AoA) are allowed and must always display uncertainty.
10. **Compute first, display second.** The UI never shows simulator state as if the
    pipeline computed it; only `magnull/eval/` and tests may read ground truth.

## Environment
- Windows 11, PowerShell, Python 3.13, venv at `.venv`, package installed with `pip install -e .`
- Tests: `pytest -v`. Scripts: `python -m scripts.<name>` from the repo root.
- Branch `v2` is the rebuild. `legacy-v1` holds the old code — never modify it.
- Commits: short, imperative, prefixed with the phase, e.g. `P3: add CFAR detector`.
- Never commit `.venv`, `data/`, model weights, or large files. Datasets live in `data/` (gitignored).

## Conventions
- IQ arrays are `complex64`. Frequencies in Hz and times in seconds internally;
  convert units only for display.
- Type hints and docstrings on public functions. Prefer pure functions.
- Python deps go in `pyproject.toml` `[project] dependencies`.

## Target layout
```
magnull/
  sources/    signal sources behind one interface: simulator, file replay (cu8/ci16/cf32, SigMF), RTL-SDR, public recordings (done)
  dsp/        spectrum, spectrogram + noise floor, detect (CFAR, bursts), features (all done)
  ml/         datasets, training, grouped evaluation, inference (ONNX)
  tracking/   contacts from bursts: association, lifecycle, hop profile, alerts
  eval/       simulator-only evaluation: contacts vs ground truth (only reader of truth)
  ops/        operator layer: risk, alert rules, allowlist, workflow, SQLite store, SigMF evidence (done)
  geo/        geolocation (TDoA/AoA, simulated network), propagation & coverage (FSPL done)
  api/        FastAPI + WebSocket (done)
ui/           React + TypeScript + CesiumJS operator console (separate npm project)
tests/  scripts/  docs/
```

## Status and roadmap
- [x] P1 Spectrum analyzer — `magnull/dsp/spectrum.py`
- [x] P2 Hopping simulator, spectrogram, percentile noise floor — `magnull/dsp/spectrogram.py`
- [x] P3 CFAR detection, burst segmentation, feature extraction, realistic burst bandwidth, interferer generators — `magnull/dsp/detect.py`, `magnull/dsp/features.py`
- [x] P4 Vertical slice: FastAPI WebSocket stream + React/Cesium globe + live spectrum/waterfall — `magnull/api/`, `ui/`
- [x] P4.5 Live RF: source interface + replay + RTL-SDR (receive only), switchable/tunable via REST, measured time ratio, free-space coverage estimate + 6 km ring, "Live RF" console tab — `magnull/sources/`, `magnull/geo/propagation.py`
Plan from P5 onward: `docs/PLAN.md` (supersedes the old P5-P10 list).
- [x] P5 Contacts from RF: demo scene, wideband detection fix, association + lifecycle, hop profile, alerts, eval module, contacts API — `magnull/tracking/`, `magnull/eval/`, `magnull/dsp/blocks.py`
- [x] P5.5 Real drone RF from a public recording: Tampere Parrot Mambo control clip (CC BY 4.0) fetched + MD5-verified as SigMF, streaming int16 replay, detector widths in Hz/s, REPLAY preset with citation, results in `docs/results/p5_5_tampere_mambo.md` — `magnull/sources/recordings.py`, `scripts/fetch_recording.py`, `scripts/analyse_recording.py`
- [x] P5.6 Spurious contacts on the recording: H1 DC artefact (supported, DC exclusion), H2 wideband fragmentation (partly, fragment merge), H3 split (not supported), H4 BLE comparison (consistent with, no claim); real-receiver detector profile; results in `docs/results/p5_5_tampere_mambo.md`
- [x] P6 Operator console: contacts rail, inspector, per-contact RF views (one burst table), alerts strip, per-contact waterfall marks, evaluation overlay (simulator only), single-sensor ring for real RF — `ui/src/components/`, `ui/src/contactViews.ts`
- [x] P7 Workflow, history, evidence: band term in association gate, transparent risk score, swarm + RF-silence (heuristic) alerts, fingerprint allowlist, NEW->CLOSED workflow with CISA tiers and action log, SQLite (`data/magnull.db`), SigMF evidence with SHA-256, history slider + CSV/JSON export — `magnull/ops/`
- [ ] P8 ML classification: public datasets, baseline + CNN, ONNX, grouped evaluation, calibration, unknown/OOD
- [ ] P9 Multi-sensor geolocation (simulated network): TDoA/AoA, EKF, uncertainty ellipses, zones
- [ ] P10 Terrain-aware coverage: SRTM, viewshed, Fresnel, ITU diffraction
- [ ] P11 Ship: README with real metrics, architecture diagram, requirements, model card, demo video

Update this checklist when a phase is completed.
