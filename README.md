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

API: `GET /health`, `GET /config`, `GET|POST /source`, `POST /source/tune`,
`GET /coverage`, `WS /ws/live`. Interactive docs are at http://localhost:8765/docs.

## Live RF page (Phase 4.5)

The **Live RF** tab in the console shows real radio activity from an RTL-SDR
dongle (or a recorded IQ file) through the same spectrogram -> CA-CFAR -> burst
pipeline, plus a computed coverage estimate on the globe. Everything is
**receive only**: the controls set where to listen (centre frequency) and how
much gain to apply. There is no transmit code.

**What an RTL-SDR can and cannot see.** It tunes roughly 24-1766 MHz (R820T
tuner, approximate; osmocom rtl-sdr wiki) at up to ~2.4 MS/s without dropping
samples. Most drone control and video links use 2.4 GHz and 5.8 GHz, which are
**out of its reach**. It can watch sub-GHz bands such as 433 / 868 / 915 MHz,
used by some long-range RC and telemetry radios. Presets for those bands are in
`magnull/sources/rtlsdr_source.py`, with the band source cited; the centre
frequencies are illustrative.

**Coverage estimate, not an emitter map.** One receiver can measure frequency,
timing and power, but not where a transmitter is (that needs several sensors:
TDoA/AoA, Phase 7). The globe instead shows how far an *assumed* emitter could
be heard in free space, from a link budget (`magnull/geo/propagation.py`):

- FSPL = 20 log10(d) + 20 log10(f) - 147.55 (d in m, f in Hz)
- sensitivity = -174 dBm/Hz + 10 log10(bandwidth) + noise figure + required SNR
- range = largest d with EIRP + Rx gain - losses - FSPL >= sensitivity, capped
  by the smooth-Earth radio horizon (4/3 Earth radius).

All inputs (EIRP, bandwidth, noise figure, required SNR, heights, losses) are
illustrative and editable on the page. No terrain, buildings or foliage
(Phase 8), so real ranges are usually much shorter. A dashed 6 km reference
ring is always drawn for scale.

### Live RF with an RTL-SDR (Windows)

1. `pip install -e .` installs `pyrtlsdr[lib]`, which bundles the librtlsdr DLLs.
2. Plug the dongle in. Run [Zadig](https://zadig.akeo.ie/), Options -> List All
   Devices, choose **Bulk-In, Interface (Interface 0)** and install **WinUSB**.
   (Windows otherwise loads a DVB-T TV driver that librtlsdr cannot use.)
3. Close other SDR programs (SDR#, SDR++), which hold the device exclusively.
4. Start the API and UI as above, open the **Live RF** tab and press
   **RTL-SDR**. Try the *FM broadcast* preset first: it is always busy, so it
   confirms the dongle and antenna work.

Or start straight on the dongle:

```powershell
$env:MAGNULL_SOURCE = "rtlsdr"; $env:MAGNULL_RTL_FREQ = "868e6"; $env:MAGNULL_RTL_GAIN = "auto"
uvicorn magnull.api.app:app --port 8765
```

If the dongle is missing, has the wrong driver, or is unplugged while running,
the API reports why in `GET /source` (`last_error`, also shown on the page) and
falls back to the simulator instead of crashing.

`/config` and `/source` report `time_ratio`: signal seconds streamed per
wall-clock second, measured over the last 5 s. The simulator shows about 0.025
(40x slow motion, by design); a real-time source shows how close to 1.0 the
pipeline keeps up, and `dropped_blocks` counts blocks skipped when it cannot.

### Replay a recording (no hardware needed)

```powershell
python -m scripts.record_iq --freq 433.92e6 --seconds 10 data/capture_433.cu8   # from the dongle
python -m scripts.record_iq --simulate --seconds 5 data/sim_hops.cu8           # simulated, illustrative
```

Then pick **Replay file** on the Live RF page (path relative to `data/`, plus
the sample rate and centre frequency used, since raw `.cu8` / `.cfile` files
carry no metadata), or set `MAGNULL_SOURCE=replay`, `MAGNULL_REPLAY_PATH`,
`MAGNULL_REPLAY_RATE` and `MAGNULL_REPLAY_FREQ`. Replay files must live under
`data/` (gitignored).

**Your location.** Set the sensor site to where the antenna is with
`MAGNULL_SITE_LAT`, `MAGNULL_SITE_LON` and `MAGNULL_SITE_ALT` so the coverage
estimate and 6 km ring are drawn around you.

The Vite proxy target can be changed with `MAGNULL_API` (default
`127.0.0.1:8765`), e.g. to run a second copy of the backend on another port.

## Contacts from RF (Phase 5)

Detected bursts are grouped into **contacts** ("one emitter we keep hearing"),
from measurements only (`magnull/tracking/`):

- **Association:** each new burst is gated against existing contacts on
  bandwidth, duration, SNR and hop timing. Bursts that overlap in time are
  assigned jointly with the Hungarian method. Bursts that match nothing start a
  TENTATIVE contact.
- **Lifecycle:** TENTATIVE -> CONFIRMED (3 of the first 4 20-ms looks hold a
  burst) -> QUIET (silent for max(5 x hop interval, 0.1 s)) -> LOST (silent for
  2 s). IDs (`C-0001`, ...) are never reused. The chosen values and how they
  were tuned are recorded in `magnull/tracking/contacts.py`; the stray-burst
  comparison can be rerun with `python -m scripts.tune_confirmation`.
- **Hop profile and waveform type:** measured hop interval, jitter, dwell,
  duty cycle, channels and occupancy, with `insufficient_evidence` below 8
  bursts. Waveform type comes from rules on measured features:
  narrowband_hopper, wideband_ofdm, fixed_carrier, swept_interferer or unknown.
- **Alerts (state only):** new confirmed contact, contact quiet, contact lost,
  hop-profile change.
- **Wideband fix:** a second, coarse-resolution CFAR pass detects bursts too wide
  for the narrow-hop guard band. A wide burst now comes out as one burst.

Every value comes from the RF pipeline. For the simulator source only, frames
also carry `eval` (each contact matched to the true emitter, with measured vs
true hop interval, bandwidth and centre, plus association purity) and
`sim_truth_tracks`. Both are produced by `magnull/eval/`, the only code outside
the tests that reads ground truth, and are labelled as simulation truth.

API: `GET /contacts`, `GET /contacts/{id}` (last 30 s of bursts, channel and
hop-interval histograms, power series), `GET /alerts`.

**How many drones.** The header's *Simulated drones* picker (1 / 5 / many)
chooses the simulator scene: 1, 5 or 10 illustrative hoppers, always plus the
oven. Equivalent: `POST /source {"kind": "simulator", "scene": "many"}`, or
`MAGNULL_SCENE=1|5|many` at startup (default 5). Picking one while a real
receiver runs switches back to the simulator. `python -m scripts.scene_sizes`
measures each preset (1 s of stream, default SNRs, seed 0):

| preset | confirmed contacts | drones matched | purity | completeness |
|---|---|---|---|---|
| 1 | 2 | 1 / 1 | 1.000 | 1.000 |
| 5 | 7 | 5 / 5 | 0.947 | 0.917 |
| many (10) | 15 | 8 / 10 | 0.728 | 0.662 |

"Many" is a crowded band on purpose: hops collide and contacts get mixed or
split, which shows where single-sensor, measurement-only association breaks
down. It is capped at 10 drones because the simulator plus pipeline then needs
about 1.6 s of compute per 50 ms block, close to the 2 s the 10 Hz live stream
allows (same script).

To see it, `python -m scripts.plot_contacts --seconds 0.3 --snr 10` draws the
demo scene's spectrogram with bursts boxed and coloured by contact, and prints
the evaluation scores in the title.

## Real drone RF from a public recording (Phase 5.5)

No SDR is needed for this: a public recording of a real drone link is replayed
through the same pipeline (replay source -> spectrum -> CA-CFAR -> bursts ->
contacts) as live IQ.

**The recording.** `Parrot_mambo_control_2G.bin` from the Tampere University
dataset: a control-link recording of a Parrot Mambo drone in the 2.4 GHz band,
made in an anechoic chamber. Interleaved 16-bit I/Q, 120 MS/s centred on
2.44 GHz, 1 s, 480,000,000 bytes, MD5 `235009c8257190ab341715fa5bc28c8c`
(all as stated in the dataset record).

> Attribution (CC BY 4.0): Miika Vuorenmaa, Jaakko Marin, Mikko Heino, Matias
> Turunen, Taneli Riihonen. "Radio-Frequency Control and Video Signal Recordings
> of Drones". Zenodo, 2020. https://doi.org/10.5281/zenodo.4264467. Licensed
> under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

```powershell
python -m scripts.fetch_recording
```

This downloads only that file into `data/recordings/` (gitignored, never
committed), checks the byte count and MD5, and writes a SigMF sidecar
(`.sigmf-meta`) with the sample rate, centre frequency, source URL, licence and
citation. The samples are already in a SigMF type (`ci16_le`), so the bytes are
kept unchanged as `.sigmf-data`.

Then, in the console, open **Live RF** and press the **REPLAY** preset
"Public drone recording — Tampere, Parrot Mambo control link". The citation is
shown with it. The replay source streams 10 ms blocks from disk and converts
int16 to complex64 per block, so the file is never loaded whole.

**Results.** `python -m scripts.analyse_recording` runs the whole file and writes
[docs/results/p5_5_tampere_mambo.md](docs/results/p5_5_tampere_mambo.md):
an FFT-size survey, contacts with measured hop interval, bandwidth and centre,
peak memory, and a comparison limited to what the dataset itself states.

**Detector settings are now in Hz and seconds** (`DetectorParams` in
`magnull/dsp/detect.py`), converted to bins for each source's sample rate. At
120 MS/s the 2.4 GHz profile picks an 8192-point FFT (14.6 kHz bins, 68 us
rows); the simulator and RTL-SDR keep exactly their previous settings.

## Tests

```powershell
pytest -v
```
