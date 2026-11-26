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
from magnull.dsp.detect import WIDEBAND_2G4
from magnull.sources.recordings import RECORDINGS
from magnull.sources.replay import FileReplaySource
from magnull.tracking.contacts import Tracker
from magnull.tracking.profile import TrackedBurst

BLOCK_SAMPLES = 1_200_000          # 10 ms at 120 MS/s: the live session's block size
TRACKER_STEP_S = 0.002             # tracker stepped in 2 ms slices, like 5 frames per block
SURVEY_FFTS = (2048, 4096, 8192, 16384)


def stream_bursts(meta: Path, fft_size: int, tracker: Tracker | None = None):
    """Stream the whole file once; return (bursts, seconds processed)."""
    src = FileReplaySource.from_sigmf(meta, loop=False)
    det = BlockDetector(src.sample_rate_hz, fft_size=fft_size, params=WIDEBAND_2G4)
    bursts, t, step = [], 0.0, BLOCK_SAMPLES / src.sample_rate_hz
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
                    tracker.update(batch, now_s=hi)
            t += step
            n_left -= BLOCK_SAMPLES
    finally:
        src.close()
    return bursts, t, src.centre_freq_hz, src.sample_rate_hz


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def survey(meta: Path) -> list[dict]:
    rows = []
    for n in SURVEY_FFTS:
        bursts, secs, _, fs = stream_bursts(meta, n)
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


def full_run(meta: Path, fft_size: int) -> dict:
    tracker = Tracker()
    tracemalloc.start()
    t0 = time.perf_counter()
    bursts, secs, centre, fs = stream_bursts(meta, fft_size, tracker)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    now = secs
    contacts = [tracker.snapshot(c, now) for c in list(tracker.active) + list(tracker.lost)]
    return dict(bursts=bursts, secs=secs, wall=wall, peak=peak, centre=centre, fs=fs,
                contacts=contacts, merged=dict(tracker.merged))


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


def report(rec, meta: Path, fft_size: int, rows: list[dict], run: dict) -> str:
    fs, centre = run["fs"], run["centre"]
    band_lo, band_hi = centre - fs / 2, centre + fs / 2
    lines = [
        f"# P5.5 results: {rec.title}",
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
        f"- Detector profile `{WIDEBAND_2G4.name}` (widths in Hz and seconds: guard "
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
        "## Full run",
        "",
        f"- Processed {run['secs']:.2f} s of signal in {run['wall']:.1f} s wall time "
        f"(time ratio {run['secs'] / run['wall']:.3f}x real time).",
        f"- Peak traced memory (tracemalloc, Python + numpy allocations): "
        f"**{run['peak'] / 1e6:.0f} MB**, against a {rec.size_bytes / 1e6:.0f} MB file.",
        f"- Bursts detected: {len(run['bursts'])}. Contacts formed: {len(run['contacts'])} "
        f"({sum(c['state'] == 'CONFIRMED' for c in run['contacts'])} confirmed at the end"
        f"{'; merges ' + str(run['merged']) if run['merged'] else ''}).",
        "",
        "| Contact | state | bursts | waveform (measured) | hop interval | dwell | channels | "
        "median bandwidth | centre | SNR median |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    inside = True
    for c in sorted(run["contacts"], key=lambda c: -c["n_bursts"]):
        rf, hp = c["rf"], c["hop_profile"]
        lo = rf["centre_hz"] - rf["span_hz"] / 2 - rf["median_bandwidth_hz"] / 2
        hi = rf["centre_hz"] + rf["span_hz"] / 2 + rf["median_bandwidth_hz"] / 2
        inside &= band_lo <= lo and hi <= band_hi
        lines.append(
            f"| {c['id']} | {c['state']} | {c['n_bursts']} | {c['waveform_type']} | "
            f"{fmt(hp['hop_interval_s'], 1e-3, 2, ' ms')} | {fmt(hp['dwell_s'], 1e-3, 2, ' ms')} | "
            f"{hp['active_channels'] if hp['active_channels'] is not None else 'n/a'} | "
            f"{rf['median_bandwidth_hz'] / 1e3:.0f} kHz | {rf['centre_hz'] / 1e9:.4f} GHz | "
            f"{rf['snr_median_db']:.1f} dB |")
    ec = edge_coincidence(run["bursts"], fft_size / fs)
    lines += [
        "",
        "### Reading the contact list",
        "",
        f"- One link-sized picture is not what comes out: {len(run['contacts'])} contacts. "
        f"{ec['n_strong']} bursts are strong (estimated SNR >= 30 dB). Of the "
        f"{ec['n_short']} short bursts (<= 2 rows) below that, **{ec['at_edge']}** "
        f"({100 * ec['at_edge'] / max(ec['n_short'], 1):.0f} %) start within 2 rows "
        "(137 us) of a strong burst's start or end.",
        *(["- Most of them coincide with strong-burst edges, which fits energy splashed "
           "across frequency at switching edges (grouped by the tracker into extra "
           "short-dwell contacts). A hypothesis from timing alone, not verified."]
          if ec["at_edge"] >= 0.5 * max(ec["n_short"], 1) else
          ["- Most of them do NOT coincide with strong-burst edges, so the timing does not "
           "support explaining them as edge splatter from the strong bursts. What they are "
           "is not established here: weaker emissions in the recording or detector "
           "artefacts are both possible, and the dataset has no labels to settle it."]),
        "- Either way, the contact count on this recording should not be read as a count "
        "of transmitters. The highest-SNR contact is the most likely candidate for the recorded control link, but the recording carries no labels to confirm it.",
        "",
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
    run = full_run(meta, fft_size)
    text = report(rec, meta, fft_size, rows, run)
    print(text)
    if not args.no_write:
        out = Path("docs/results/p5_5_tampere_mambo.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
