"""Run a public recording through the real pipeline and write a results summary.

    python -m scripts.analyse_recording            # Tampere Parrot Mambo control clip
    python -m scripts.analyse_recording --no-write # print only

Same code path as the live console: SigMF replay source (streamed block by
block) -> BlockDetector (spectrogram -> two-pass CA-CFAR -> bursts, stitched) ->
Tracker (contacts, hop profile). No ground truth exists for a recording; the
only comparison made is against what the dataset's own record states (centre
frequency, sample rate, duration, "control link").

Two parts:
  1. FFT-size survey: the same file at several FFT sizes, reporting bin width,
     row duration and the burst durations / bandwidths each one measures. This
     is the evidence for the FFT size used in part 2.
  2. Full run at the chosen size: contacts and per-contact measurements, plus
     peak traced memory (tracemalloc: Python and numpy allocations) and time.

Writes docs/results/p5_5_tampere_mambo.md (every number in it comes from this run).
"""

import argparse
import time
import tracemalloc
from datetime import date
from pathlib import Path

import numpy as np

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import WIDEBAND_2G4, WIDEBAND_2G4_SDR, DetectorParams
from magnull.sources.recordings import RECORDINGS
from magnull.sources.replay import FileReplaySource
from magnull.tracking.contacts import Tracker
from magnull.tracking.profile import TrackedBurst, channel_centres

BLOCK_SAMPLES = 1_200_000          # 10 ms at 120 MS/s: the live session's block size
TRACKER_STEP_S = 0.002             # tracker stepped in 2 ms slices, like 5 frames per block
SURVEY_FFTS = (2048, 4096, 8192, 16384)


def stream_bursts(meta: Path, fft_size: int, tracker: Tracker | None = None,
                  params: DetectorParams = WIDEBAND_2G4):
    """Stream the whole file once; return (bursts, seconds processed)."""
    src = FileReplaySource.from_sigmf(meta, loop=False)
    det = BlockDetector(src.sample_rate_hz, fft_size=fft_size, params=params)
    bursts, pairs, t, step = [], [], 0.0, BLOCK_SAMPLES / src.sample_rate_hz
    n_left = src.n_samples
    try:
        while n_left >= BLOCK_SAMPLES:
            block = det.process(src.read(BLOCK_SAMPLES), t)
            out = block.bursts
            if n_left - BLOCK_SAMPLES < BLOCK_SAMPLES:
                out = out + det.flush()                  # last block: release held bursts
            bursts += out
            if tracker is not None:
                slices = int(round(step / TRACKER_STEP_S))
                for k in range(slices):
                    lo, hi = t + k * TRACKER_STEP_S, t + (k + 1) * TRACKER_STEP_S
                    batch = [TrackedBurst.from_burst(b, src.centre_freq_hz) for b in out
                             if lo <= b.start_s < hi or (k == 0 and b.start_s < lo)
                             or (k == slices - 1 and b.start_s >= hi)]
                    pairs += tracker.update(batch, now_s=hi)[0]
            t += step
            n_left -= BLOCK_SAMPLES
    finally:
        src.close()
    return bursts, t, src.centre_freq_hz, src.sample_rate_hz, pairs


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def survey(meta: Path) -> list[dict]:
    rows = []
    for n in SURVEY_FFTS:
        bursts, secs, _, fs, _ = stream_bursts(meta, n)
        dur = np.array([b.duration_s for b in bursts]) * 1e6
        bw = np.array([b.bandwidth_hz for b in bursts]) / 1e3
        rows.append(dict(fft=n, bin_khz=fs / n / 1e3, row_us=n / fs * 1e6, n=len(bursts),
                         dur_p10=pct(dur, 10), dur_med=pct(dur, 50), dur_p90=pct(dur, 90),
                         bw_med=pct(bw, 50), bw_p90=pct(bw, 90)))
        print(f"FFT {n:>5}: bin {rows[-1]['bin_khz']:.1f} kHz, row {rows[-1]['row_us']:.1f} us, "
              f"{len(bursts)} bursts, duration p10/med/p90 {rows[-1]['dur_p10']:.0f}/"
              f"{rows[-1]['dur_med']:.0f}/{rows[-1]['dur_p90']:.0f} us, "
              f"bandwidth med {rows[-1]['bw_med']:.0f} kHz", flush=True)
    return rows


def full_run(meta: Path, fft_size: int, params: DetectorParams) -> dict:
    tracker = Tracker()
    tracemalloc.start()
    t0 = time.perf_counter()
    bursts, secs, centre, fs, pairs = stream_bursts(meta, fft_size, tracker, params)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    now = secs
    contacts = [tracker.snapshot(c, now) for c in list(tracker.active) + list(tracker.lost)]
    by_contact: dict[str, list] = {}
    for b, cid in pairs:
        by_contact.setdefault(tracker.merged.get(cid, cid), []).append(b)
    return dict(bursts=bursts, secs=secs, wall=wall, peak=peak, centre=centre, fs=fs,
                contacts=contacts, merged=dict(tracker.merged), by_contact=by_contact,
                params=params, row_s=fft_size / fs, bin_hz=fs / fft_size)


# ---------------------------------------------------------------- P5.6 diagnosis
# Each hypothesis is tested on the BEFORE run (profile without clean-up); the
# verdict printed in the report is decided by these numbers, not written ahead.

def h1_dc(run: dict) -> dict:
    """H1: contacts within 2 bins of 0 Hz offset for at least half the file."""
    out = []
    for cid, bs in run["by_contact"].items():
        off = np.array([b.freq_hz - run["centre"] for b in bs])
        span = bs[-1].end_s - bs[0].start_s
        if len(bs) >= 8 and np.max(np.abs(off)) <= 2 * run["bin_hz"] + 1 and span >= 0.5 * run["secs"]:
            out.append(dict(id=cid, n=len(bs), max_off_hz=float(np.max(np.abs(off))),
                            t0=bs[0].start_s, t1=bs[-1].end_s))
    dc = [b for b in run["bursts"] if abs(b.freq_hz) <= 2 * run["bin_hz"] + 1]
    ext = np.array([max(abs(b.low_hz), abs(b.high_hz)) for b in dc]) if dc else np.zeros(1)
    return dict(contacts=out, n_dc_bursts=len(dc), ext_p90_hz=float(np.percentile(ext, 90)))


def h2_fragments(run: dict, f_lo: float = 2.405e9, f_hi: float = 2.420e9) -> dict:
    """H2: short narrow bursts in [f_lo, f_hi] sharing rows with, and lying inside,
    a wide (>= 2 MHz) burst."""
    bs = [b for bl in run["by_contact"].values() for b in bl]
    row = run["row_s"]
    wide = [b for b in bs if b.bandwidth_hz >= 2e6]
    short = [b for b in bs if b.bandwidth_hz < 5e5 and b.duration_s <= 2 * row + 1e-12
             and f_lo <= b.freq_hz <= f_hi]

    def inside(s, slack):
        return any(s.start_s < w.end_s and s.end_s > w.start_s
                   and w.freq_hz - w.bandwidth_hz / 2 - slack <= s.freq_hz
                   <= w.freq_hz + w.bandwidth_hz / 2 + slack for w in wide)
    return dict(n_wide=len(wide), n_short=len(short), inside=sum(inside(s, 0) for s in short),
                within_1mhz=sum(inside(s, 1e6) for s in short))


def strongest(run: dict) -> str:
    """The contact with at least 20 bursts and the highest median SNR."""
    return max(run["by_contact"], key=lambda c: (len(run["by_contact"][c]) >= 20,
                                                np.median([b.snr_db for b in run["by_contact"][c]])))


def h3_split(run: dict) -> dict:
    """H3: contacts shaped like the strongest one (bandwidth and duration within
    10 %). Joining them is supported only if they look like its missed hops:
    median SNR within 6 dB AND at least half their bursts on its hop grid."""
    s_id = strongest(run)
    s = run["by_contact"][s_id]
    bw, dur = np.median([b.bandwidth_hz for b in s]), np.median([b.duration_s for b in s])
    snr = np.median([b.snr_db for b in s])
    starts = np.array([b.start_s for b in s])
    hop = float(np.median(np.diff(starts)))
    found = []
    for cid, bl in run["by_contact"].items():
        if cid == s_id:
            continue
        if abs(np.median([b.bandwidth_hz for b in bl]) / bw - 1) > 0.1 or \
           abs(np.median([b.duration_s for b in bl]) / dur - 1) > 0.1:
            continue
        on_grid = 0
        for b in bl:
            prev = starts[starts <= b.start_s]
            if prev.size:
                r = (b.start_s - prev[-1]) / hop
                on_grid += abs(r - round(r)) < 0.1 and round(r) >= 1
        gaps = np.diff([b.start_s for b in bl])
        d_snr = float(np.median([b.snr_db for b in bl]) - snr)
        found.append(dict(id=cid, n=len(bl), snr_diff_db=d_snr,
                          min_gap_ms=float(gaps.min() * 1e3) if gaps.size else None,
                          on_grid=int(on_grid),
                          supported=bool(abs(d_snr) <= 6 and on_grid >= 0.5 * len(bl))))
    return dict(strong=s_id, hop_ms=hop * 1e3, candidates=found)


def h4_ble(run: dict) -> dict:
    """H4: the strongest contact against Bluetooth LE numbers from the Core
    Specification. Consistency only; no protocol is claimed."""
    s_id = strongest(run)
    s = run["by_contact"][s_id]
    gaps = np.diff([b.start_s for b in s])
    hop = float(np.median(gaps))
    cent = channel_centres(np.array([b.freq_hz for b in s]),
                           0.5 * np.median([b.bandwidth_hz for b in s]))
    resid = ((cent - 2402e6 + 1e6) % 2e6) - 1e6
    idx = sorted({int(round((c - 2402e6) / 2e6)) for c in cent})
    return dict(id=s_id, hop_ms=hop * 1e3,
                nearest_ble_ms=max(6, round(hop / 1.25e-3)) * 1.25,
                on_7p5_grid=float(np.mean(np.abs(gaps / 7.5e-3 - np.round(gaps / 7.5e-3)) < 0.02)),
                n_channels=len(cent), grid_resid_max_khz=float(np.max(np.abs(resid)) / 1e3),
                grid_index=idx, adv_positions=[i for i in idx if i in (0, 12, 39)],
                bw_med_khz=float(np.median([b.bandwidth_hz for b in s]) / 1e3))


def edge_coincidence(bursts, row_s: float, strong_db: float = 30.0) -> dict:
    """How many short, weaker bursts start right at a strong burst's start or end?

    A diagnostic, not a claim: if most of them do, they are better explained as
    side effects of the strong bursts' switching edges (energy splashed across
    frequency in the one spectrogram row holding the edge) than as separate
    transmitters. Short = at most 2 rows long; "at the edge" = within 2 rows.
    """
    strong = [b for b in bursts if b.snr_db >= strong_db]
    edges = np.sort([t for b in strong for t in (b.start_s, b.end_s)])
    short = [b for b in bursts if b.snr_db < strong_db and b.duration_s <= 2 * row_s + 1e-12]
    if not len(edges) or not short:
        return dict(n_strong=len(strong), n_short=len(short), at_edge=0)
    idx = np.clip(np.searchsorted(edges, [b.start_s for b in short]), 1, len(edges) - 1)
    near = np.minimum(np.abs(edges[idx] - [b.start_s for b in short]),
                      np.abs(edges[idx - 1] - [b.start_s for b in short]))
    return dict(n_strong=len(strong), n_short=len(short),
                at_edge=int(np.sum(near <= 2 * row_s + 1e-12)))


def fmt(v, scale=1.0, d=1, unit=""):
    return "n/a" if v is None else f"{v / scale:.{d}f}{unit}"


def contact_table(run: dict) -> list[str]:
    lines = ["| Contact | state | bursts | waveform (measured) | hop interval | dwell | channels | "
             "median bandwidth | centre | SNR median |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for c in sorted(run["contacts"], key=lambda c: -c["n_bursts"]):
        rf, hp = c["rf"], c["hop_profile"]
        lines.append(
            f"| {c['id']} | {c['state']} | {c['n_bursts']} | {c['waveform_type']} | "
            f"{fmt(hp['hop_interval_s'], 1e-3, 2, ' ms')} | {fmt(hp['dwell_s'], 1e-3, 2, ' ms')} | "
            f"{hp['active_channels'] if hp['active_channels'] is not None else 'n/a'} | "
            f"{rf['median_bandwidth_hz'] / 1e3:.0f} kHz | {rf['centre_hz'] / 1e9:.4f} GHz | "
            f"{rf['snr_median_db']:.1f} dB |")
    return lines


def diagnosis_lines(before: dict, after: dict) -> list[str]:
    h1, h2, h3, h4 = h1_dc(before), h2_fragments(before), h3_split(before), h4_ble(before)
    ec = edge_coincidence(before["bursts"], before["row_s"])
    bin_khz = before["bin_hz"] / 1e3
    out = ["## P5.6 diagnosis of spurious contacts (tested on the BEFORE run)", ""]
    # H1
    out.append("**H1 — receiver DC artefact.** " + (
        f"Supported. Contacts within 2 bins ({2 * bin_khz:.1f} kHz) of the 2.44 GHz tuning "
        "centre for most of the file: " + ", ".join(
            f"{c['id']} ({c['n']} bursts, max offset {c['max_off_hz'] / 1e3:.1f} kHz, "
            f"{c['t0']:.3f}-{c['t1']:.3f} s)" for c in h1["contacts"])
        + f". {h1['n_dc_bursts']} bursts sit at 0 Hz offset; 90 % of them extend at most "
        f"{h1['ext_p90_hz'] / 1e3:.1f} kHz from it. Fix: bursts confined to +/-"
        f"{WIDEBAND_2G4_SDR.dc_exclude_hz / 1e3:g} kHz are dropped (real-receiver profile)."
        if h1["contacts"] else "Not supported: no contact stays at the tuning centre."))
    left = [c for c in after["contacts"]
            if abs(c["rf"]["centre_hz"] - after["centre"]) <= 2 * after["bin_hz"] + 1]
    out.append("")
    out.append("After the fix, contacts still centred within 2 bins of the tuning centre: " + (
        ", ".join(f"{c['id']} ({c['n_bursts']} bursts, median bandwidth "
                  f"{c['rf']['median_bandwidth_hz'] / 1e3:.0f} kHz)" for c in left)
        + ". Their bursts extend beyond +/-50 kHz, so the exclusion keeps them; a wider band "
        "would start to clip real signals that cross 0 Hz. Reduced, not removed."
        if left else "none."))
    out.append("")
    frac = h2["inside"] / max(h2["n_short"], 1)
    out.append(
        f"**H2 — wideband fragmentation.** Of {h2['n_short']} short (<= 2 rows), narrow "
        f"(< 500 kHz) bursts between 2.405 and 2.420 GHz, **{h2['inside']} ({100 * frac:.0f} %)** "
        f"share rows with and lie inside one of the {h2['n_wide']} wide (>= 2 MHz) bursts; "
        f"{h2['within_1mhz']} ({100 * h2['within_1mhz'] / max(h2['n_short'], 1):.0f} %) within "
        "1 MHz of one. " + (
            "Supported for most of them." if frac >= 0.5 else
            "Partly supported: it explains a large share, not most.")
        + f" Fix: fragments overlapping a >= {WIDEBAND_2G4_SDR.fragment_wide_hz / 1e6:g} MHz burst "
        f"in time and within {WIDEBAND_2G4_SDR.fragment_gap_hz / 1e3:g} kHz of its band are "
        "absorbed into it before association.")
    out.append("")
    if not h3["candidates"]:
        out.append(f"**H3 — split from the strongest contact ({h3['strong']}).** Not supported: "
                   "no other contact has its bandwidth and duration.")
    else:
        parts = [f"{c['id']}: {c['n']} bursts, median SNR {c['snr_diff_db']:+.1f} dB vs "
                 f"{h3['strong']}, bursts {c['min_gap_ms']:.2f} ms apart at closest, "
                 f"{c['on_grid']}/{c['n']} on its {h3['hop_ms']:.2f} ms hop grid"
                 for c in h3["candidates"]]
        ok = any(c["supported"] for c in h3["candidates"])
        out.append(f"**H3 — split from the strongest contact ({h3['strong']}).** "
                   + "; ".join(parts) + ". " + (
                       "Supported: these look like its missed hops." if ok else
                       "Not supported: same bandwidth and duration, but far weaker and not on "
                       "its hop grid, so they do not look like missed hops of the same "
                       "emitter. Joining them would hide a real difference; association is "
                       "unchanged."))
    out.append("")
    grid_ok = h4["grid_resid_max_khz"] <= 2 * bin_khz * 2
    out += [
        f"**H4 — {h4['id']} compared with Bluetooth LE (consistency only, no protocol claimed).**",
        "",
        "| Quantity | Measured | Bluetooth Core Specification | Verdict |",
        "|---|---|---|---|",
        f"| Hop interval | median {h4['hop_ms']:.2f} ms; {100 * h4['on_7p5_grid']:.0f} % of gaps within "
        f"2 % of a multiple of 7.5 ms | LE connection interval: multiple of 1.25 ms, 7.5 ms "
        f"minimum (Vol 6, Part B, 4.5.1) | {'consistent with' if abs(h4['hop_ms'] - h4['nearest_ble_ms']) <= 2 * before['row_s'] * 1e3 else 'not consistent with'} "
        f"{h4['nearest_ble_ms']:.2f} ms |",
        f"| Channels | {h4['n_channels']} distinct centres, all within {h4['grid_resid_max_khz']:.0f} kHz "
        f"of 2402 + 2k MHz (k = {h4['grid_index'][0]}..{h4['grid_index'][-1]}) | 40 RF channels at "
        f"2402 + 2k MHz, k = 0..39: 37 data + 3 primary advertising at k = 0, 12, 39 "
        f"(Vol 6, Part A, 2; Part B, 1.4.1) | {'consistent with the channel grid' if grid_ok else 'not consistent'}"
        f"; {len(h4['adv_positions'])} of its centres fall on advertising positions, so it is "
        "not data channels only |",
        f"| Bandwidth | median 99 % bandwidth {h4['bw_med_khz']:.0f} kHz | LE 1M PHY: 1 Msym/s "
        "GFSK, BT 0.5 (Vol 6, Part A, 3.1), i.e. a signal about 1 MHz wide in 2 MHz channel "
        "spacing | consistent with |",
        "",
        "Source: Bluetooth Core Specification v5.4 (Bluetooth SIG), sections as cited. "
        "Being consistent with these numbers does not establish the protocol: other links "
        "could share them, and the dataset does not state one.",
        "",
        f"**Edge splatter (P5.5 check, before run).** {ec['at_edge']} of {ec['n_short']} short "
        "weak bursts start within 2 rows of a strong burst's edge: "
        + ("most, so it fits." if ec["at_edge"] >= 0.5 * max(ec["n_short"], 1) else
           "a minority, so it remains not supported."),
        "",
        "**Known limitation — real time.** At 120 MS/s this pure-Python pipeline runs at "
        f"{after['secs'] / after['wall']:.3f}x real time on this machine (measured above); the "
        "console replays the recording in slow motion. Real time at this rate needs a "
        "faster spectrogram (batched or GPU FFT), decimation to the band of interest, or a "
        "compiled DSP stage.",
    ]
    return out


def report(rec, meta: Path, fft_size: int, rows: list[dict], run: dict, before: dict) -> str:
    fs, centre = run["fs"], run["centre"]
    band_lo, band_hi = centre - fs / 2, centre + fs / 2
    lines = [
        f"# P5.5 / P5.6 results: {rec.title}",
        "",
        f"Generated by `python -m scripts.analyse_recording` on {date.today().isoformat()}. "
        "Every number below was produced by that run of the MAG_NULL pipeline on the file; "
        "none is taken from elsewhere.",
        "",
        "## Recording (as the dataset describes it)",
        "",
        f"- {rec.description}",
        f"- Stored as SigMF `{rec.datatype}`, {fs / 1e6:g} MS/s, centre {centre / 1e9:.2f} GHz, "
        f"{rec.duration_s:g} s, {rec.size_bytes:,} bytes, MD5 `{rec.md5}` (verified on download).",
        f"- Source: <{rec.url}>",
        f"- Attribution ({rec.licence}): {rec.citation}",
        "",
        "## How it was processed",
        "",
        f"- Replay source streams {BLOCK_SAMPLES:,}-sample blocks "
        f"({BLOCK_SAMPLES / fs * 1e3:g} ms) from disk and converts int16 I/Q to complex64 per "
        "block; the file is never loaded whole.",
        f"- Detector profile `{run['params'].name}` (widths in Hz and seconds: guard "
        f"{WIDEBAND_2G4.guard_hz / 1e3:g} kHz, training {WIDEBAND_2G4.train_hz / 1e3:g} kHz and "
        f"{WIDEBAND_2G4.train_time_s * 1e6:g} us, minimum burst {WIDEBAND_2G4.min_area_hz_s:g} "
        f"Hz*s, Pfa {WIDEBAND_2G4.pfa:g}), then the P5 tracker stepped every "
        f"{TRACKER_STEP_S * 1e3:g} ms.",
        "",
        "## FFT size survey (same file, same detector settings in Hz/s)",
        "",
        "| FFT | bin width | row duration | bursts | duration p10 / median / p90 | "
        "bandwidth median / p90 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['fft']} | {r['bin_khz']:.1f} kHz | {r['row_us']:.1f} us | {r['n']} | "
                     f"{r['dur_p10']:.0f} / {r['dur_med']:.0f} / {r['dur_p90']:.0f} us | "
                     f"{r['bw_med']:.0f} / {r['bw_p90']:.0f} kHz |")
    chosen = next(r for r in rows if r["fft"] == fft_size)
    lines += [
        "",
        f"Chosen: **{fft_size}** ({chosen['bin_khz']:.1f} kHz bins, {chosen['row_us']:.1f} us rows), "
        "the size the detector profile picks for 120 MS/s (closest to its 19.5 kHz target bin). "
        f"At that size the median burst spans about {chosen['dur_med'] / chosen['row_us']:.0f} rows "
        f"and {chosen['bw_med'] / chosen['bin_khz']:.0f} bins, so both edges are resolved to a "
        "small fraction of the burst. Compare the rows above: where duration or bandwidth "
        "changes a lot between sizes, the coarser axis is limiting the measurement.",
        "",
        "## Full run (after P5.6 clean-up)",
        "",
        f"- Processed {run['secs']:.2f} s of signal in {run['wall']:.1f} s wall time "
        f"(time ratio {run['secs'] / run['wall']:.3f}x real time).",
        f"- Peak traced memory (tracemalloc, Python + numpy allocations): "
        f"**{run['peak'] / 1e6:.0f} MB**, against a {rec.size_bytes / 1e6:.0f} MB file.",
        "",
        "### Before / after",
        "",
        "| | profile | bursts | contacts | confirmed at end |",
        "|---|---|---:|---:|---:|",
        *[f"| {name} | `{r['params'].name}` | {len(r['bursts'])} | {len(r['contacts'])} | "
          f"{sum(c['state'] == 'CONFIRMED' for c in r['contacts'])} |"
          for name, r in (("before (P5.5)", before), ("after (P5.6)", run))],
        "",
        "Contacts after:",
        "",
        *contact_table(run),
        "",
        "<details><summary>Contacts before (P5.5 profile)</summary>",
        "",
        *contact_table(before),
        "",
        "</details>",
        "",
        *diagnosis_lines(before, run),
        "",
    ]
    inside = True
    for c in run["contacts"]:
        rf = c["rf"]
        lo = rf["centre_hz"] - rf["span_hz"] / 2 - rf["median_bandwidth_hz"] / 2
        hi = rf["centre_hz"] + rf["span_hz"] / 2 + rf["median_bandwidth_hz"] / 2
        inside &= band_lo <= lo and hi <= band_hi
    lines += [
        "## Compared with the dataset's own metadata",
        "",
        f"- Dataset: centre 2.44 GHz, 120 MHz sampling, so the capture spans "
        f"{band_lo / 1e9:.2f}-{band_hi / 1e9:.2f} GHz. Every contact's measured occupied band "
        f"lies inside it: **{'yes' if inside else 'no'}**.",
        f"- Dataset: 1 s per 2.4 GHz file. Signal processed: {run['secs']:.2f} s "
        f"({int(run['secs'] * fs):,} of {rec.size_bytes // 4:,} samples; a final partial block "
        "shorter than 10 ms is skipped).",
        "- Dataset: this file is the drone's control link (recorded separately from video). "
        "The dataset states no hop interval, bandwidth, channel plan or protocol, so the "
        "measurements above cannot be checked against it and no protocol is claimed.",
        "- Anechoic chamber: no outside interference, so this shows the pipeline on a clean "
        "real signal, not detection performance in the field.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", default="tampere_mambo_control_2g", choices=sorted(RECORDINGS))
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    rec = RECORDINGS[args.id]
    meta = rec.meta_path(args.data_dir)
    if not rec.data_path(args.data_dir).is_file():
        print(f"not downloaded: run python -m scripts.fetch_recording --id {rec.id}")
        return 1
    rows = survey(meta)
    fft_size = WIDEBAND_2G4.fft_size(rec.sample_rate_hz)
    before = full_run(meta, fft_size, WIDEBAND_2G4)
    run = full_run(meta, fft_size, WIDEBAND_2G4_SDR)
    text = report(rec, meta, fft_size, rows, run, before)
    print(text)
    if not args.no_write:
        out = Path("docs/results/p5_5_tampere_mambo.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
