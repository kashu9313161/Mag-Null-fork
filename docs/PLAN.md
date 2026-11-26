# MAG_NULL v2 — final plan from P5 onward

Status when written: P1–P4.5 done (spectrum, spectrogram, CFAR bursts, features,
FastAPI + Cesium console, live RTL-SDR/replay sources, free-space coverage).
Research basis: `docs/research/counter-drone-console-features.md`.
This plan merges our plan with useful parts of a second (ChatGPT) plan.

## 1. Goal

When a drone's radio link is heard, one screen shows everything a passive
signal-analysis system can honestly know about it: a contact with an ID and a
lifecycle, its measured RF evidence and hop profile, a classification with
calibrated confidence (or "unknown emitter"), a risk score that shows its
reasons, an operator workflow, and a replayable history with RF evidence.

**Order principle: compute first, display second.** Every value on screen comes
from the RF pipeline, from evaluation code (clearly labelled), or is shown as
unavailable with a reason. The UI never displays simulator state as if the
pipeline computed it. (This is the v1 failure mode.)

## 2. Positioning (from the research)

- Peer group: signal-analytic systems (CRFS RFeye, R&S ARDRONIS, Aaronia AARTOS),
  not decode-based ones (D-Fend, Sentrycs, Remote ID / DroneID readers).
- Decode-only fields are shown greyed out as "not available — passive signal
  analysis": serial number, exact drone GPS position / altitude / velocity,
  home point, exact pilot GPS.
- Deliberate strengths: uncertainty always shown, dedicated hop-pattern views,
  measured RF parameters on the card, a risk score with visible reasons,
  contact-state fields, an audited workflow. (Not found in public vendor
  material — never claim vendors lack them.)
- Wording: "contact", "risk", "awareness". No targeting language or styling.

## 3. Shared models (Python `magnull/api/schemas.py` + TypeScript `ui/src/types.ts`)

- **ContactSnapshot**: `id` (`C-0001`, never reused), `state`, `first_heard_s`,
  `last_heard_s`, `n_bursts`, `waveform_type`, `rf` evidence, `hop_profile`,
  `classification` (null until P8), `location` (null with reason until P9),
  `risk` (P7), `operator` (P7).
- **State**: TENTATIVE / CONFIRMED / QUIET / LOST internally (standard tracking
  terms); UI may show "Acquiring / Tracking / Quiet / Lost".
- **waveform_type**: narrowband_hopper / wideband_ofdm / fixed_carrier /
  swept_interferer / unknown — from measured features only, never labels.
- **RfEvidence**: centre and span (Hz), median bandwidth, SNR now / median /
  peak, power series, recent burst count.
- **HopProfile**: recent channel sequence, active channel count, channel
  occupancy, hop interval + jitter, dwell, duty cycle, stability score,
  method, confidence. Below an evidence threshold every value is replaced by
  `insufficient_evidence: true`.
- **Location**: position + `provenance` (`simulated_truth` |
  `multi_sensor_estimate`) + optional uncertainty (ellipse / covariance).
- **Alert**: time, contact ID, type, severity, human-readable reason.
- **EvalMatch** (simulator only): contact ID ↔ truth emitter ID, measured vs
  true hop interval, bandwidth, centre; association purity.

## 4. Phases

### P5 — Contacts from RF (backend)

- **Demo scene** (seeded, reproducible): two illustrative FHSS emitters with
  different hop intervals and bandwidths, one illustrative swept interferer
  (oven). Simulator truth includes per-emitter map trajectories — truth only.
- **Wideband detection fix**: the CFAR guard is sized for narrow hops, so a wide
  OFDM burst masks itself. Add a wide-guard second pass (or coarser resolution)
  and merge. Test with an illustrative OFDM burst.
- **Association** (no simulator labels): gate each new burst against existing
  contacts on bandwidth, duration, power and timing consistency; assign
  simultaneous bursts with the Hungarian method
  (`scipy.optimize.linear_sum_assignment`); unmatched bursts start TENTATIVE.
- **Lifecycle**: confirm with M-of-N; QUIET after no bursts for
  `max(k × hop_interval, t_min)`; LOST after a timeout. Starting values from the
  tracking literature (MathWorks radarTracker defaults: confirm 2-of-3, delete
  after 5-of-5 misses). Tune on the scene; record chosen values and why.
- **Hop profile + waveform type** from measured features, with
  `insufficient_evidence` below threshold.
- **Alerts (state only)**: new confirmed contact, contact quiet, contact lost,
  hop-profile change.
- **Evaluation module** (`magnull/eval/`, simulator only): matches contacts to
  truth emitters and produces `EvalMatch` records. The only place outside tests
  that reads ground truth.
- **API**: frames gain `contacts`, `alerts`, and — simulator only — `eval`
  matches and `sim_truth_tracks` (a list, replacing the single
  `sim_truth_position`). REST: `GET /contacts`, `GET /contacts/{id}` (bursts from
  the last 30 s, histograms, power series).
- **Tests vs ground truth**: two hoppers → two contacts; association purity and
  completeness ≥ 0.95 at 10 dB in-band SNR (metrics defined in the test);
  oven → its own `swept_interferer` contact; noise only → zero confirmed
  contacts in 60 s; transmitter stops → QUIET then LOST on time; hop interval
  within 5% of truth; wide OFDM burst → one burst; detection / tracking /
  feature code never imports the simulator (enforced by a test).
- **Script**: `plot_contacts.py` — spectrogram with bursts coloured by contact.

### P5.5 — Real drone RF from a public recording (no hardware)

The owner has no SDR yet, so real RF comes from recordings. A recording is the
same RF the project targets, captured earlier by another receiver; the P4.5
replay source runs it through the real spectrum -> CFAR -> bursts -> contacts
pipeline exactly as if it were live.

- **Pick a dataset first, download nothing large yet.** Evaluate candidates from
  `docs/research/` and the plan (DroneDetect, CageDroneRF, RFUAV, DroneRF, any
  SigMF drone capture): access (open or login), licence, format (complex IQ or
  real-valued), sample rate, centre frequency, file sizes, and what each file
  is labelled as. Report a short comparison to the owner and wait for a choice.
  Prefer complex IQ of a drone remote-controller link, with a clip under ~2 GB.
- **Fetch script** `scripts/fetch_recording.py`: downloads only the chosen
  clip into `data/recordings/` (gitignored), verifies size / checksum, and
  records source URL, licence and citation in a sidecar metadata file.
- **Converter** to the replay source's format (or SigMF), keeping sample rate
  and centre frequency. Real-valued data is converted to complex IQ with a
  Hilbert transform, documented.
- **Detector parameters in physical units.** Guard and training widths and
  minimum burst sizes are set in Hz and seconds, not bins, so the same detector
  works at the recording's sample rate (often far above 20 MS/s). Existing
  tests must still pass.
- **Replay preset** in the Live RF workspace: "Public drone recording —
  <dataset name>", labelled REPLAY, with the dataset citation visible.
- **Results, honestly reported:** contacts found, measured hop interval,
  bandwidth and centre per contact, compared only against what the dataset's
  own metadata states. No protocol or performance claims beyond that.
- **Tests:** a small (few MB) excerpt or synthetic stand-in proves the
  conversion and the unit handling; the full recording is never committed.
- Interview line this enables: "a real drone link, from a public dataset,
  processed by my own pipeline."

### P6 — Operator console (UI)

- **Layout**: contacts rail (left) · spectrum + waterfall (centre) · selected
  contact inspector (right) · 3D map as supporting context (collapsible).
  Existing source controls, coverage, spectrum, waterfall and burst table stay
  in the Live RF workspace.
- **Contacts rail**: ID, state, waveform/class, confidence, band, last heard,
  risk; sortable; selection drives every panel.
- **Inspector**: state and confidence; first / last heard; RF evidence; hop
  profile; every unavailable field with its reason ("needs multi-sensor
  geolocation", "needs ML — P8", "not available — passive signal analysis").
- **Per-contact RF views** (all from one burst table): hop pattern (frequency vs
  time dots), channel occupancy histogram, hop-interval histogram, SNR / power
  timeline, fingerprint scatter (bandwidth vs duration, all contacts, selected
  highlighted).
- **Waterfall highlighting**: burst boxes coloured per contact; selected bright,
  others subdued.
- **Alerts strip**: in-app alerts with reasons.
- **Map**: sensor and coverage ring. Real / replay RF: heard contacts shown as a
  ring pulse at the sensor, "position unknown — single sensor".
  Simulator: truth tracks appear only with the **evaluation overlay** toggled
  on, labelled `SIMULATION TRUTH — NOT RF GEOLOCATION`, alongside the measured
  vs true comparison for the selected contact.
- Colour-blind-safe palette; never colour alone.
- **Checks**: TypeScript compile, production build, a few component tests.
- **Manual acceptance**: an operator can select either drone contact, find its
  latest RF evidence and hop profile on one screen, tell the interferer apart
  from measurements alone, and never mistake simulation truth for geolocation.

### P7 — Workflow, history, evidence

- **Risk score**: transparent weighted sum, every term shown.
- **More alert rules**: several drone-like contacts at once (swarm, one grouped
  alert); RF silence after rising power (v1's terminal-guidance idea, labelled
  heuristic); allowlisted contacts suppressed. Drone-class rules arrive with P8.
- **Workflow**: NEW → ACKNOWLEDGED → CLASSIFIED (friendly / unknown /
  suspicious) → DISPOSITION → CLOSED, using CISA's three response tiers
  (benign: log; suspicious: document and monitor; criminal or safety risk:
  report). Notes, timestamps, every action logged.
- **Allowlist by RF fingerprint** (band + hop interval + bandwidth), not serial.
- **Storage**: SQLite in `data/` — contacts, bursts, alerts, actions, evidence.
- **Evidence**: rolling IQ ring buffer; on alert save ±N s as SigMF with a
  SHA-256 hash in the record.
- **History and replay**: time slider through the same UI. Export CSV / JSON.

### P8 — ML classification

Public datasets, baseline + CNN, ONNX inference, recording-grouped evaluation,
calibration, unknown / OOD result, model card. Live use: classify replayed
dataset IQ; a simulator-trained model is separate and labelled "sim-trained".
Contact-level class aggregates per-burst probabilities, so confidence grows
with evidence.

### P9 — Multi-sensor geolocation (simulated network)

3–4 simulated receivers with realistic delay, attenuation and timing error;
TDoA + AoA; EKF with a constant-velocity model; gating + GNN. Positions with
uncertainty ellipses; single-sensor bearing as a wedge; growing ellipse while
QUIET; sensor health; zones, zone alerts, time-to-zone. Estimated tracks only
for contacts with multi-sensor evidence.

### P10 — Terrain-aware coverage

SRTM terrain, viewshed, Fresnel clearance, ITU terrain diffraction; coverage
labelled by model tier.

### P11 — Ship

README with real metrics and how each was produced, architecture diagram,
requirements with acceptance criteria, model card, reproducible demo scene,
2-minute demo video.

## 5. Decisions (defaults in force unless the owner changes them)

1. DroneID physical-layer presence detection (waveform only, never demodulate)
   is allowed in principle but out of scope until a wideband SDR: it needs
   ≥15.36 MHz at 2.4 / 5.8 GHz, beyond the RTL-SDR.
2. The owner has no SDR yet. Real RF comes from recordings (P5.5) until hardware
   arrives. With an RTL-SDR, live RF would come from sub-GHz bands (433 / 868 / 915 MHz);
   2.4 GHz contacts come from the simulator or replay.

## 6. Order and cuts

P5 → P5.5 → P6 → P7 is the demo. If time runs short, cut P10 first, then reduce P9 to a
two-sensor bearing-only demo, then optional views. Never cut grouped ML
evaluation or the compute-first principle.
