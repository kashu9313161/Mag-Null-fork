"""Live session: SignalSource -> spectrogram -> CA-CFAR -> bursts, cut into frames.

The session works in blocks: it reads `block_s` of IQ from the source, runs the
P3 detection chain on the whole block, then slices it into `frames_per_block`
frames that the broadcaster sends at 10 Hz. The next block is computed on a
worker thread while the current one is streamed.

Timing depends on the source:
  * simulator (20 MS/s): each 100 ms frame covers 2.5 ms of signal, so the RF
    plays about 40x slow motion -- Python cannot process 20 MS/s live.
  * RTL-SDR / replay at 2.4 MS/s: each frame covers 100 ms of signal, so the
    stream can run in real time if the pipeline keeps up. Whether it does is
    MEASURED by the broadcaster (`time_ratio` in /config and /source).

A real-time source (RTL-SDR) is read on its own thread into a short queue, so
the dongle keeps delivering while the previous block is processed. If the
pipeline falls behind, the oldest block is dropped and counted.

Ground truth: sources return IQ only (CLAUDE.md rule 1). The one simulated
thing that leaves this module is the drone position, sent only when the
source is the simulator and named `sim_truth_position` to say so.
"""

import math
import os
import queue
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from magnull.api.schemas import BurstOut, Config, Frame, Position, Site, SourceSpec
from magnull.dsp.detect import ca_cfar, segment_bursts
from magnull.dsp.spectrogram import compute_spectrogram, estimate_noise_floor
from magnull.sources.base import SignalSource, SourceError, SourceUnavailable
from magnull.sources.simulated import SimulatorSource

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_SITE = Site(lat=28.6139, lon=77.2090, alt_m=216.0)    # New Delhi
MAX_BLOCK_SAMPLES = 1_200_000     # 0.5 s at 2.4 MS/s; bounds the work done per block


@dataclass
class LiveConfig:
    site: Site = field(default_factory=lambda: DEFAULT_SITE)
    fft_size: int = 1024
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
            path=env("MAGNULL_REPLAY_PATH"))
        return cls(site=site, startup=spec, data_dir=Path(env("MAGNULL_DATA_DIR", "data")))


def open_source(spec: SourceSpec, cfg: LiveConfig) -> SignalSource:
    """Build the source a spec asks for. Raises SourceUnavailable / SourceError."""
    if spec.kind == "simulator":
        return SimulatorSource(sample_rate_hz=20e6, seed=cfg.seed)
    if spec.kind == "rtlsdr":
        from magnull.sources.rtlsdr_source import RtlSdrSource      # noqa: PLC0415
        return RtlSdrSource(centre_freq_hz=spec.centre_freq_hz,
                            sample_rate_hz=spec.sample_rate_hz, gain_db=spec.gain_db)
    if spec.kind == "replay":
        from magnull.sources.replay import FileReplaySource         # noqa: PLC0415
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


def sim_drone_position(t_s: float, site: Site, radius_m: float = 1500.0,
                       period_s: float = 240.0) -> Position:
    """SIMULATED drone on a figure-of-eight around the sensor (display only).

    Local flat-earth approximation: north/east offsets in metres become
    latitude/longitude offsets. Fine over a few kilometres.
    """
    w = 2 * math.pi * t_s / period_s
    east = radius_m * math.sin(w)
    north = radius_m * math.sin(w) * math.cos(w)
    lat = site.lat + math.degrees(north / EARTH_RADIUS_M)
    lon = site.lon + math.degrees(east / (EARTH_RADIUS_M * math.cos(math.radians(site.lat))))
    alt = site.alt_m + 120.0 + 20.0 * math.sin(3 * w)
    return Position(lat=lat, lon=lon, alt_m=alt)


def downsample_db(power_lin: np.ndarray, bins: int) -> list[float]:
    """Average adjacent bins in linear power, return dB rounded for the wire."""
    grouped = power_lin.reshape(*power_lin.shape[:-1], bins, -1).mean(axis=-1)
    return np.round(10 * np.log10(grouped + 1e-12), 1).tolist()


def process_block(iq: np.ndarray, sample_rate_hz: float, centre_freq_hz: float,
                  cfg: LiveConfig, timing: Timing, index: int) -> list[dict]:
    """Detect bursts in one block of IQ and slice it into frame payloads."""
    # Remove the block's mean: real dongles have a DC offset that would otherwise
    # sit at 0 Hz as a permanent "signal". (Harmless for the simulator, mean ~ 0.)
    iq = iq - iq.mean()
    times, freqs, power_db = compute_spectrogram(iq, sample_rate_hz, cfg.fft_size)
    power = 10 ** (power_db / 10)
    detections, noise = ca_cfar(power, pfa=cfg.pfa)
    row_dt = cfg.fft_size / sample_rate_hz
    bursts = segment_bursts(detections, power, noise, times, freqs, row_dt)

    floor = downsample_db(10 ** (estimate_noise_floor(power_db) / 10), cfg.display_bins)
    t0 = index * timing.block_s                     # block start in stream time
    frames = []
    for rows in np.array_split(np.arange(len(times)), timing.frames_per_block):
        lo, hi = times[rows[0]] - row_dt / 2, times[rows[-1]] + row_dt / 2
        frames.append(dict(
            t_s=t0 + hi,
            centre_freq_hz=centre_freq_hz,
            spectrum_db=downsample_db(power[rows].mean(axis=0), cfg.display_bins),
            noise_floor_db=floor,
            bursts=[BurstOut(start_s=t0 + b.start_s, end_s=t0 + b.end_s, freq_hz=b.freq_hz,
                             bandwidth_hz=b.bandwidth_hz, snr_db=round(b.snr_db, 1),
                             peak_power_db=round(b.peak_power_db, 1))
                    for b in bursts if lo <= b.start_s < hi],
        ))
    return frames


def compute_block(cfg: LiveConfig, source: SignalSource, index: int,
                  timing: Timing | None = None) -> list[dict]:
    """Read one block straight from `source` and process it (non-real-time path)."""
    timing = timing or timing_for(source)
    centre = source.centre_freq_hz
    iq = source.read(int(round(timing.block_s * source.sample_rate_hz)))
    return process_block(iq, source.sample_rate_hz, centre, cfg, timing, index)


class LiveSession:
    """Hands out frames one at a time, computing the next block in the background."""

    def __init__(self, cfg: LiveConfig, source: SignalSource, config_id: int = 0):
        self.cfg = cfg
        self.source = source
        self.timing = timing_for(source)
        self.config_id = config_id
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
        return process_block(iq, self.source.sample_rate_hz, centre, self.cfg,
                             self.timing, index)

    def next_frame(self, wall_t_s: float) -> Frame:
        """The next frame. Raises SourceError if the source failed."""
        if not self._frames:
            self._frames.extend(self._pending.result())
            self._block += 1
            self._pending = self._pool.submit(self._compute, self._block)
        payload = self._frames.popleft()
        self._seq += 1
        sim = (sim_drone_position(wall_t_s, self.cfg.site)
               if self.source.kind == "simulator" else None)
        return Frame(seq=self._seq, config_id=self.config_id, sim_truth_position=sim, **payload)

    def public_config(self, time_ratio: float | None) -> Config:
        """What a client needs to draw this session's frames (served at /config)."""
        cfg, fs = self.cfg, self.source.sample_rate_hz
        bin_hz = fs / cfg.fft_size
        group = cfg.fft_size // cfg.display_bins
        return Config(
            site=cfg.site, sample_rate_hz=fs, fft_size=cfg.fft_size,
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
