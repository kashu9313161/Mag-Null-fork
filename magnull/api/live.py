"""Live session: simulator -> spectrogram -> CA-CFAR -> bursts, cut into frames.

Python cannot process 20 MS/s in real time, so the session works in blocks:
it simulates `block_s` of signal, runs the P3 detection chain on the whole
block, then slices it into `frames_per_block` frames. With the defaults each
100 ms frame covers 2.5 ms of signal, so the RF plays in slow motion (about
40x). The next block is computed on a worker thread while the current one is
being streamed.

Ground truth: the simulator's truth is discarded here (CLAUDE.md rule 1).
The only truth that leaves this module is the drone position, which is
simulated for display and named `sim_truth_position` to say so.
"""

import math
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from magnull.api.schemas import BurstOut, Config, Frame, Position, Site
from magnull.dsp.detect import ca_cfar, segment_bursts
from magnull.dsp.spectrogram import compute_spectrogram, estimate_noise_floor
from magnull.sources.simulator import FHSSConfig, OvenConfig, scene

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_SITE = Site(lat=28.6139, lon=77.2090, alt_m=216.0)    # New Delhi


def default_emitters() -> list:
    """Two ILLUSTRATIVE hoppers on separate halves of the band + an illustrative oven."""
    channels = np.linspace(-8e6, 8e6, 16)
    return [
        FHSSConfig(channels_hz=tuple(channels[channels < 0]), snr_db=15, label="A"),
        FHSSConfig(channels_hz=tuple(channels[channels > 0]), hop_interval_s=3e-3,
                   duty=0.6, snr_db=10, label="B"),
        OvenConfig(),
    ]


@dataclass
class LiveConfig:
    site: Site = field(default_factory=lambda: DEFAULT_SITE)
    sample_rate_hz: float = 20e6
    fft_size: int = 1024
    display_bins: int = 256
    block_s: float = 0.05
    frames_per_block: int = 20
    frame_rate_hz: float = 10.0
    pfa: float = 1e-6
    seed: int = 0
    emitters: list = field(default_factory=default_emitters)

    @classmethod
    def from_env(cls) -> "LiveConfig":
        """Sensor site from MAGNULL_SITE_LAT / _LON / _ALT (defaults: New Delhi)."""
        site = Site(lat=float(os.environ.get("MAGNULL_SITE_LAT", DEFAULT_SITE.lat)),
                    lon=float(os.environ.get("MAGNULL_SITE_LON", DEFAULT_SITE.lon)),
                    alt_m=float(os.environ.get("MAGNULL_SITE_ALT", DEFAULT_SITE.alt_m)))
        return cls(site=site)

    def public(self) -> Config:
        """The part of the configuration a client needs (served at /config)."""
        bin_hz = self.sample_rate_hz / self.fft_size
        group = self.fft_size // self.display_bins
        first_bin = -self.sample_rate_hz / 2
        return Config(
            site=self.site, sample_rate_hz=self.sample_rate_hz, fft_size=self.fft_size,
            display_bins=self.display_bins,
            freq_start_hz=first_bin + bin_hz * (group - 1) / 2,
            freq_step_hz=bin_hz * group, frame_rate_hz=self.frame_rate_hz,
            signal_s_per_frame=self.block_s / self.frames_per_block, source="simulator")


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


def compute_block(cfg: LiveConfig, index: int) -> list[dict]:
    """Simulate one block, detect bursts, and slice it into frame payloads."""
    iq, _truth = scene(cfg.sample_rate_hz, cfg.block_s, cfg.emitters,
                       seed=cfg.seed + index)      # truth deliberately discarded
    times, freqs, power_db = compute_spectrogram(iq, cfg.sample_rate_hz, cfg.fft_size)
    power = 10 ** (power_db / 10)
    detections, noise = ca_cfar(power, pfa=cfg.pfa)
    block_dt = cfg.fft_size / cfg.sample_rate_hz
    bursts = segment_bursts(detections, power, noise, times, freqs, block_dt)

    floor = downsample_db(10 ** (estimate_noise_floor(power_db) / 10), cfg.display_bins)
    t0 = index * cfg.block_s                        # block start in stream time
    frames = []
    for rows in np.array_split(np.arange(len(times)), cfg.frames_per_block):
        lo, hi = times[rows[0]] - block_dt / 2, times[rows[-1]] + block_dt / 2
        frames.append(dict(
            t_s=t0 + hi,
            spectrum_db=downsample_db(power[rows].mean(axis=0), cfg.display_bins),
            noise_floor_db=floor,
            bursts=[BurstOut(start_s=t0 + b.start_s, end_s=t0 + b.end_s, freq_hz=b.freq_hz,
                             bandwidth_hz=b.bandwidth_hz, snr_db=round(b.snr_db, 1),
                             peak_power_db=round(b.peak_power_db, 1))
                    for b in bursts if lo <= b.start_s < hi],
        ))
    return frames


class LiveSession:
    """Hands out frames one at a time, computing the next block in the background."""

    def __init__(self, cfg: LiveConfig):
        self.cfg = cfg
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._frames: deque[dict] = deque()
        self._block = 0
        self._pending: Future = self._pool.submit(compute_block, cfg, 0)
        self._seq = 0

    def next_frame(self, wall_t_s: float) -> Frame:
        """The next frame; `wall_t_s` (seconds since start) drives the drone path."""
        if not self._frames:
            self._frames.extend(self._pending.result())
            self._block += 1
            self._pending = self._pool.submit(compute_block, self.cfg, self._block)
        payload = self._frames.popleft()
        self._seq += 1
        return Frame(seq=self._seq, sim_truth_position=sim_drone_position(wall_t_s, self.cfg.site),
                     **payload)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
