"""Live session: SignalSource -> bursts -> contacts, cut into ~10 Hz frames.

The session works in blocks: it reads `block_s` of IQ from the source, runs
detection (spectrogram -> two-pass CA-CFAR -> bursts, stitched across block
edges) on the whole block, then slices it into `frames_per_block` frames. The
tracker is stepped once per frame slice, so every frame carries the contact
picture as of that frame's stream time. The next block is computed on a worker
thread while the current one is streamed.

Timing depends on the source:
  * simulator (20 MS/s): each 100 ms frame covers 2.5 ms of signal, so the RF
    plays about 40x slow motion -- Python cannot process 20 MS/s live.
  * RTL-SDR / replay at 2.4 MS/s: each frame covers 100 ms of signal, so the
    stream can run in real time if the pipeline keeps up. Whether it does is
    MEASURED by the broadcaster (`time_ratio` in /config and /source).

A real-time source (RTL-SDR) is read on its own thread into a short queue, so
the dongle keeps delivering while the previous block is processed. If the
pipeline falls behind, the oldest block is dropped and counted.

Ground truth (CLAUDE.md rules 1 and 10): sources return IQ only, and detection,
tracking and features never see truth. For the simulator source a
`magnull.eval.live.LiveEvaluation` adds clearly labelled evaluation output
(`eval`, `sim_truth_tracks`) to each frame; this module never reads truth itself.
"""

import os
import queue
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from magnull.api.schemas import BurstOut, Config, Frame, Site, SourceSpec
from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import params_for_source
from magnull.dsp.spectrogram import estimate_noise_floor
from magnull.eval.live import LiveEvaluation
from magnull.sources.base import SignalSource, SourceError, SourceUnavailable
from magnull.sources.demo import SCENES, demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.ops.service import Operations
from magnull.tracking.contacts import IdAllocator, Tracker
from magnull.tracking.profile import TrackedBurst, channel_centres

DEFAULT_SITE = Site(lat=28.6139, lon=77.2090, alt_m=216.0)    # New Delhi
MAX_BLOCK_SAMPLES = 1_200_000     # 0.5 s at 2.4 MS/s; bounds the work done per block


@dataclass
class LiveConfig:
    site: Site = field(default_factory=lambda: DEFAULT_SITE)
    fft_size: int | None = None         # None: chosen per source from the detector profile
    display_bins: int = 256
    frame_rate_hz: float = 10.0
    pfa: float = 1e-6
    seed: int = 0
    startup: SourceSpec = field(default_factory=SourceSpec)
    data_dir: Path = Path("data")       # replay files must live under here

    @classmethod
    def from_env(cls) -> "LiveConfig":
        """Site from MAGNULL_SITE_LAT/_LON/_ALT; startup source from MAGNULL_SOURCE etc."""
        env = os.environ.get
        site = Site(lat=float(env("MAGNULL_SITE_LAT", DEFAULT_SITE.lat)),
                    lon=float(env("MAGNULL_SITE_LON", DEFAULT_SITE.lon)),
                    alt_m=float(env("MAGNULL_SITE_ALT", DEFAULT_SITE.alt_m)))
        kind = env("MAGNULL_SOURCE", "simulator")
        gain = env("MAGNULL_RTL_GAIN", "auto")
        spec = SourceSpec(
            kind=kind,
            centre_freq_hz=float(env("MAGNULL_RTL_FREQ" if kind == "rtlsdr"
                                     else "MAGNULL_REPLAY_FREQ", 433.92e6)),
            sample_rate_hz=float(env("MAGNULL_REPLAY_RATE", 2.4e6)),
            gain_db=None if gain == "auto" else float(gain),
            path=env("MAGNULL_REPLAY_PATH"),
            scene=env("MAGNULL_SCENE", "5"))
        return cls(site=site, startup=spec, data_dir=Path(env("MAGNULL_DATA_DIR", "data")))


def open_source(spec: SourceSpec, cfg: LiveConfig) -> SignalSource:
    """Build the source a spec asks for. Raises SourceUnavailable / SourceError."""
    if spec.kind == "simulator":
        src = SimulatorSource(sample_rate_hz=20e6, seed=cfg.seed,
                              demo=demo_scene(seed=cfg.seed, n_drones=SCENES[spec.scene]))
        src.scene = spec.scene
        return src
    if spec.kind == "rtlsdr":
        from magnull.sources.rtlsdr_source import RtlSdrSource      # noqa: PLC0415
        return RtlSdrSource(centre_freq_hz=spec.centre_freq_hz,
                            sample_rate_hz=spec.sample_rate_hz, gain_db=spec.gain_db)
    if spec.kind == "replay":
        from magnull.sources.replay import FileReplaySource         # noqa: PLC0415
        if spec.recording:
            from magnull.sources.recordings import RECORDINGS        # noqa: PLC0415
            rec = RECORDINGS.get(spec.recording)
            if rec is None:
                raise SourceUnavailable(f"unknown recording {spec.recording!r}")
            if not rec.data_path(cfg.data_dir).is_file():
                raise SourceUnavailable(
                    f"{rec.title} is not downloaded yet: run "
                    f"`python -m scripts.fetch_recording --id {rec.id}` (writes to "
                    f"{cfg.data_dir}/recordings/, {rec.size_bytes / 1e6:.0f} MB)")
            src = FileReplaySource.from_sigmf(rec.meta_path(cfg.data_dir), label=rec.title)
            src.recording = rec
            return src
        if not spec.path:
            raise SourceUnavailable("replay needs a file path under the data directory")
        root = cfg.data_dir.resolve()
        path = (root / spec.path).resolve()
        if root not in path.parents:
            raise SourceUnavailable(f"replay files must be inside {cfg.data_dir}/")
        return FileReplaySource(path, spec.sample_rate_hz, spec.centre_freq_hz)
    raise SourceError(f"unknown source kind {spec.kind!r}")


@dataclass(frozen=True)
class Timing:
    block_s: float
    frames_per_block: int

    @property
    def signal_s_per_frame(self) -> float:
        return self.block_s / self.frames_per_block


def timing_for(source: SignalSource) -> Timing:
    """Simulator: P4's 50 ms blocks in 20 frames (slow motion). Others: 100 ms of
    signal per frame (real time at 10 Hz), unless that is too many samples."""
    if source.kind == "simulator":
        return Timing(0.05, 20)
    return Timing(min(0.5, MAX_BLOCK_SAMPLES / source.sample_rate_hz), 5)


def summarize(snap: dict) -> dict:
    """The contact summary sent in every frame (UI P6/P7 perf fix).

    Frames go out 10 times a second to every client, and full snapshots made
    them 30-80 KB (measured with scripts/measure_stream.py), almost all of it
    per-contact detail only the inspector needs for ONE contact. Frames keep
    the same schema but drop the heavy lists (power series, channel sequence and
    occupancy, risk-term breakdown, workflow history); the console fetches the
    selected contact's full snapshot from GET /contacts/{id} about once a second.
    """
    out = dict(snap)
    out["rf"] = dict(snap["rf"], power_series=[])
    out["hop_profile"] = dict(snap["hop_profile"], channel_sequence_hz=None,
                              channel_occupancy=None)
    if snap.get("risk"):
        out["risk"] = dict(snap["risk"], terms=[])
    if snap.get("operator"):
        out["operator"] = dict(snap["operator"], history=[])
    return out


def downsample_db(power_lin: np.ndarray, bins: int) -> list[float]:
    """Average adjacent bins in linear power, return dB rounded for the wire."""
    grouped = power_lin.reshape(*power_lin.shape[:-1], bins, -1).mean(axis=-1)
    return np.round(10 * np.log10(grouped + 1e-12), 1).tolist()


class Pipeline:
    """Detection + tracking (+ evaluation for the simulator) for one source.

    Not thread-safe by itself; LiveSession serialises access with a lock.
    """

    def __init__(self, cfg: LiveConfig, source: SignalSource, timing: Timing,
                 ids: IdAllocator | None = None, ops: "Operations | None" = None):
        self.cfg = cfg
        self.ops = ops                  # P7 operator layer (risk, rules, storage, evidence)
        self.source = source
        self.timing = timing
        self.detector = BlockDetector(source.sample_rate_hz, cfg.fft_size, cfg.pfa,
                                      params=params_for_source(source.kind, source.sample_rate_hz))
        self.fft_size = self.detector.fft_size
        self.tracker = Tracker(ids=ids)
        self.evaluation = LiveEvaluation(source) if source.kind == "simulator" else None
        self.lock = threading.Lock()
        self._centre: float | None = None

    def process(self, iq: np.ndarray, centre_freq_hz: float, index: int) -> list[dict]:
        """One block of IQ -> frame payloads (spectrum, bursts, contacts, alerts, eval)."""
        cfg, timing = self.cfg, self.timing
        t0 = index * timing.block_s                     # block start in stream time
        block = self.detector.process(iq, t0)
        if self.ops is not None:
            self.ops.on_block(t0, iq)
        floor = downsample_db(10 ** (estimate_noise_floor(block.power_db) / 10),
                              cfg.display_bins)
        frames = []
        with self.lock:
            retune_alerts = []
            if self._centre is not None and centre_freq_hz != self._centre:
                retune_alerts = self.tracker.retune(t0)
            self._centre = centre_freq_hz
            rows_all = np.array_split(np.arange(len(block.times_s)), timing.frames_per_block)
            for k, rows in enumerate(rows_all):
                lo = t0 + k * timing.signal_s_per_frame
                hi = lo + timing.signal_s_per_frame
                mine = [b for b in block.bursts
                        if lo <= b.start_s < hi or (k == 0 and b.start_s < lo)]
                tracked = [TrackedBurst.from_burst(b, centre_freq_hz) for b in mine]
                pairs, alerts = self.tracker.update(tracked, now_s=hi)
                owner = {id(tb): self.tracker.resolve(cid) for tb, cid in pairs}
                snaps = self.tracker.snapshots(hi)
                ev = tracks = None
                if self.evaluation is not None:
                    self.evaluation.update(pairs, lo - 2 * timing.block_s, hi + timing.block_s,
                                           self.tracker.merged)
                    ev = self.evaluation.matches(snaps)
                    tracks = self.evaluation.tracks(hi, cfg.site.lat, cfg.site.lon,
                                                    cfg.site.alt_m)
                out_bursts = [BurstOut(start_s=b.start_s, end_s=b.end_s, freq_hz=b.freq_hz,
                                       bandwidth_hz=b.bandwidth_hz, snr_db=round(b.snr_db, 1),
                                       peak_power_db=round(b.peak_power_db, 1),
                                       contact_id=owner.get(id(tb)))
                              for b, tb in zip(mine, tracked)]
                alert_dicts = [vars(a) for a in (retune_alerts + alerts)]
                if self.ops is not None:
                    absolute = [dict(b.model_dump(), freq_hz=b.freq_hz + centre_freq_hz)
                                for b in out_bursts]
                    snaps, alert_dicts = self.ops.on_frame(hi, snaps, alert_dicts, absolute)
                spectrum = (downsample_db(block.power_lin[rows].mean(axis=0), cfg.display_bins)
                            if len(rows) else floor)
                frames.append(dict(
                    t_s=hi, centre_freq_hz=centre_freq_hz, spectrum_db=spectrum,
                    noise_floor_db=floor,
                    bursts=out_bursts, contacts=[summarize(s) for s in snaps], alerts=alert_dicts,
                    eval=ev, sim_truth_tracks=tracks))
                retune_alerts = []
        return frames

    def contact_detail(self, contact_id: str, window_s: float = 30.0) -> dict | None:
        """GET /contacts/{id}: snapshot + last 30 s of bursts + histograms."""
        with self.lock:
            c = self.tracker.find(contact_id)
            if c is None:
                return None
            bursts = list(c.bursts)
            now = c.last_heard_s
            snap = self.tracker.snapshot(c, now)
            if self.ops is not None:                 # full enriched snapshot (risk, workflow)
                snap = self.ops.latest(contact_id) or snap
        recent = [b for b in bursts if b.start_s >= now - window_s]
        freqs = np.array([b.freq_hz for b in recent])
        tol = 0.5 * float(np.median([b.bandwidth_hz for b in recent]))
        centres = channel_centres(freqs, tol)
        nearest = np.argmin(np.abs(freqs[:, None] - centres[None, :]), axis=1)
        gaps = np.diff([b.start_s for b in recent])
        gaps = gaps[gaps > 0]
        hist = []
        if gaps.size:
            counts, edges = np.histogram(gaps, bins=30)
            hist = [[float((a + b) / 2), int(n)] for a, b, n in zip(edges, edges[1:], counts)]
        return dict(
            contact=snap,
            bursts=[dict(start_s=b.start_s, end_s=b.end_s, freq_hz=b.freq_hz,
                         bandwidth_hz=b.bandwidth_hz, snr_db=b.snr_db,
                         peak_power_db=b.peak_power_db) for b in recent],
            channel_histogram=[[float(f), int(np.sum(nearest == i))]
                               for i, f in enumerate(centres)],
            hop_interval_histogram=hist,
            power_series=[[b.start_s, b.peak_power_db] for b in recent])


def compute_block(cfg: LiveConfig, source: SignalSource, index: int,
                  timing: Timing | None = None) -> list[dict]:
    """Read and process one block with a fresh pipeline (handy for tests)."""
    timing = timing or timing_for(source)
    pipe = Pipeline(cfg, source, timing)
    centre = source.centre_freq_hz
    iq = source.read(int(round(timing.block_s * source.sample_rate_hz)))
    return pipe.process(iq, centre, index)


class LiveSession:
    """Hands out frames one at a time, computing the next block in the background."""

    def __init__(self, cfg: LiveConfig, source: SignalSource, config_id: int = 0,
                 ids: IdAllocator | None = None, ops: "Operations | None" = None):
        self.cfg = cfg
        self.source = source
        self.timing = timing_for(source)
        self.config_id = config_id
        self.pipeline = Pipeline(cfg, source, self.timing, ids, ops)
        if ops is not None:
            ops.start_session(source.kind, source.describe(), source.sample_rate_hz,
                              source.centre_freq_hz)
        self.dropped_blocks = 0
        self._n = int(round(self.timing.block_s * source.sample_rate_hz))
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        if source.realtime:
            self._queue: queue.Queue = queue.Queue(maxsize=2)
            self._reader = threading.Thread(target=self._read_loop, daemon=True)
            self._reader.start()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._frames: deque[dict] = deque()
        self._block = 0
        self._pending: Future = self._pool.submit(self._compute, 0)
        self._seq = 0

    # -- real-time sources: keep reading while the previous block is processed
    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = (self.source.centre_freq_hz, self.source.read(self._n))
            except Exception as e:          # noqa: BLE001 -- handed to the consumer
                item = e
            if self._queue.full():
                try:
                    self._queue.get_nowait()        # pipeline is behind: drop the oldest
                    self.dropped_blocks += 1
                except queue.Empty:
                    pass
            self._queue.put(item)
            if isinstance(item, Exception):
                return

    def _next_iq(self) -> tuple[float, np.ndarray]:
        if not self.source.realtime:
            return self.source.centre_freq_hz, self.source.read(self._n)
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if isinstance(item, Exception):
                raise item
            return item
        raise SourceError("session closed")

    def _compute(self, index: int) -> list[dict]:
        centre, iq = self._next_iq()
        return self.pipeline.process(iq, centre, index)

    def next_frame(self, wall_t_s: float = 0.0) -> Frame:
        """The next frame. Raises SourceError if the source failed."""
        if not self._frames:
            self._frames.extend(self._pending.result())
            self._block += 1
            self._pending = self._pool.submit(self._compute, self._block)
        payload = self._frames.popleft()
        self._seq += 1
        return Frame(seq=self._seq, config_id=self.config_id, **payload)

    def public_config(self, time_ratio: float | None) -> Config:
        """What a client needs to draw this session's frames (served at /config)."""
        cfg, fs, n = self.cfg, self.source.sample_rate_hz, self.pipeline.fft_size
        bin_hz = fs / n
        group = n // cfg.display_bins
        return Config(
            site=cfg.site, sample_rate_hz=fs, fft_size=n,
            display_bins=cfg.display_bins,
            freq_start_hz=-fs / 2 + bin_hz * (group - 1) / 2,
            freq_step_hz=bin_hz * group, frame_rate_hz=cfg.frame_rate_hz,
            signal_s_per_frame=self.timing.signal_s_per_frame, source=self.source.kind,
            centre_freq_hz=self.source.centre_freq_hz, time_ratio=time_ratio,
            config_id=self.config_id)

    def close(self) -> None:
        """Stop the reader and worker, then release the source (blocking)."""
        self._stop.set()
        if self._reader is not None:
            self._reader.join(timeout=3)
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.source.close()
