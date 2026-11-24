"""Per-contact measurements: RF evidence, hop profile and waveform type.

Everything here is computed from the contact's own detected bursts (centre
frequency, bandwidth, timing, SNR, instantaneous extent). No labels, no simulator
(CLAUDE.md rules 1 and 10). When there are too few bursts to say anything, the
hop profile says so (`insufficient_evidence: True`) instead of guessing.

Thresholds marked ILLUSTRATIVE are engineering choices for the demo scene, not
values from any standard.
"""

from dataclasses import dataclass

import numpy as np

MIN_BURSTS_FOR_PROFILE = 8          # below this the hop profile is "insufficient evidence"
SWEPT_EXTENT_RATIO = 0.15           # ILLUSTRATIVE: instantaneous extent / bandwidth below this = swept
WIDEBAND_HZ = 2e6                   # ILLUSTRATIVE: median bandwidth at or above this = wideband
MIN_HOP_CHANNELS = 3                # distinct channels needed to call it a hopper
INTERVAL_TOLERANCE = 0.10           # a gap within 10 % of a whole number of hop intervals is "on grid"


@dataclass(frozen=True)
class TrackedBurst:
    """A detected burst as the tracker keeps it: stream time, ABSOLUTE frequency."""
    start_s: float
    end_s: float
    freq_hz: float
    bandwidth_hz: float
    snr_db: float
    peak_power_db: float
    row_extent_hz: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @classmethod
    def from_burst(cls, b, centre_freq_hz: float = 0.0) -> "TrackedBurst":
        """From a dsp.detect.Burst (stream time, offset frequency) and the tuning."""
        return cls(b.start_s, b.end_s, b.freq_hz + centre_freq_hz, b.bandwidth_hz,
                   b.snr_db, b.peak_power_db, b.row_extent_hz)


def channel_centres(freqs_hz: np.ndarray, tolerance_hz: float) -> np.ndarray:
    """Cluster centre frequencies: sorted, a new channel wherever the gap > tolerance.
    Returns each channel's mean frequency. (Same rule as dsp.features.count_channels.)"""
    f = np.sort(np.asarray(freqs_hz, dtype=float))
    if f.size == 0:
        return f
    groups = np.split(f, np.where(np.diff(f) > tolerance_hz)[0] + 1)
    return np.array([g.mean() for g in groups])


def rf_evidence(bursts: list[TrackedBurst], now_s: float, recent_s: float = 1.0,
                series_len: int = 60) -> dict:
    """Measured RF parameters of one contact (all from its bursts)."""
    f = np.array([b.freq_hz for b in bursts])
    bw = np.array([b.bandwidth_hz for b in bursts])
    snr = np.array([b.snr_db for b in bursts])
    lo = float((f - bw / 2).min())
    hi = float((f + bw / 2).max())
    return dict(
        centre_hz=(lo + hi) / 2, span_hz=hi - lo,
        median_bandwidth_hz=float(np.median(bw)),
        snr_now_db=float(snr[-1]), snr_median_db=float(np.median(snr)),
        snr_peak_db=float(snr.max()),
        power_series=[[round(b.start_s, 4), round(b.peak_power_db, 1)]
                      for b in bursts[-series_len:]],
        recent_burst_count=int(sum(b.start_s >= now_s - recent_s for b in bursts)),
    )


def hop_profile(bursts: list[TrackedBurst], sequence_len: int = 16) -> dict:
    """Hop pattern of one contact, or `insufficient_evidence` if too few bursts.

    method:
      hop interval  median gap between consecutive burst starts (robust to a
                    missed or merged burst, which only produces an occasional 2x gap)
      jitter        rms distance of each gap from the nearest whole multiple of
                    the hop interval
      stability     fraction of gaps within 10 % of a whole multiple
      channels      centre frequencies clustered with tolerance 0.5 x median bandwidth
      confidence    stability x min(1, n_bursts / 32)  (grows with evidence)
    """
    n = len(bursts)
    empty = dict(insufficient_evidence=True, n_bursts=n, min_bursts=MIN_BURSTS_FOR_PROFILE,
                 channel_sequence_hz=None, active_channels=None, channel_occupancy=None,
                 hop_interval_s=None, jitter_s=None, dwell_s=None, duty_cycle=None,
                 stability=None, method=None, confidence=None)
    if n < MIN_BURSTS_FOR_PROFILE:
        return empty
    starts = np.array([b.start_s for b in bursts])
    gaps = np.diff(starts)
    gaps = gaps[gaps > 0]
    if gaps.size < 2:
        return empty
    interval = float(np.median(gaps))
    multiples = np.maximum(np.round(gaps / interval), 1)
    resid = gaps - multiples * interval
    stability = float(np.mean(np.abs(resid) <= INTERVAL_TOLERANCE * interval))
    dwell = float(np.median([b.duration_s for b in bursts]))
    freqs = np.array([b.freq_hz for b in bursts])
    tol = 0.5 * float(np.median([b.bandwidth_hz for b in bursts]))
    centres = channel_centres(freqs, tol)
    nearest = centres[np.argmin(np.abs(freqs[:, None] - centres[None, :]), axis=1)]
    occupancy = [[round(float(c), 1), round(float(np.mean(nearest == c)), 3)] for c in centres]
    return dict(
        insufficient_evidence=False, n_bursts=n, min_bursts=MIN_BURSTS_FOR_PROFILE,
        channel_sequence_hz=[round(float(x), 1) for x in nearest[-sequence_len:]],
        active_channels=int(centres.size), channel_occupancy=occupancy,
        hop_interval_s=interval, jitter_s=float(np.sqrt(np.mean(resid ** 2))),
        dwell_s=dwell, duty_cycle=min(1.0, dwell / interval), stability=stability,
        method="median start-to-start gap; channels clustered at 0.5 x median bandwidth",
        confidence=stability * min(1.0, n / 32),
    )


def waveform_type(bursts: list[TrackedBurst], profile: dict) -> tuple[str, str]:
    """(waveform_type, reason) from measured features only. Rules, in order:

    1. too few bursts                                   -> unknown
    2. instantaneous extent << bandwidth (sweeping)     -> swept_interferer
    3. median bandwidth >= 2 MHz (ILLUSTRATIVE)         -> wideband_ofdm
    4. >= 3 distinct channels                           -> narrowband_hopper
    5. a single channel                                 -> fixed_carrier
    6. otherwise (2 channels)                           -> unknown
    "wideband_ofdm" is an assumption from width and flatness alone; nothing here
    demodulates the signal.
    """
    if len(bursts) < MIN_BURSTS_FOR_PROFILE or profile.get("insufficient_evidence"):
        return "unknown", f"fewer than {MIN_BURSTS_FOR_PROFILE} bursts"
    bw = float(np.median([b.bandwidth_hz for b in bursts]))
    ratio = float(np.median([b.row_extent_hz / max(b.bandwidth_hz, 1.0) for b in bursts]))
    if ratio < SWEPT_EXTENT_RATIO:
        return "swept_interferer", (f"instantaneous width is {ratio:.0%} of the "
                                    f"{bw / 1e6:.2f} MHz occupied band: a carrier sweeping")
    if bw >= WIDEBAND_HZ:
        return "wideband_ofdm", f"median bandwidth {bw / 1e6:.1f} MHz, not sweeping"
    channels = profile["active_channels"]
    if channels >= MIN_HOP_CHANNELS:
        return "narrowband_hopper", (f"{channels} channels, hop interval "
                                     f"{profile['hop_interval_s'] * 1e3:.2f} ms")
    if channels == 1:
        return "fixed_carrier", "one channel"
    return "unknown", f"{channels} channels: neither fixed nor clearly hopping"
