"""Features measured from detected bursts (never from simulator ground truth).

Per burst: duration, bandwidth, centre frequency, SNR.
Per burst sequence (bursts believed to come from one emitter): hop interval,
dwell time, duty cycle, number of distinct channels, frequency span.

Grouping bursts into per-emitter sequences is tracking (magnull/tracking, P5); here the
caller passes in a sequence.
"""

from dataclasses import dataclass

import numpy as np

from magnull.dsp.detect import Burst


@dataclass(frozen=True)
class BurstFeatures:
    duration_s: float
    bandwidth_hz: float
    freq_hz: float
    snr_db: float


@dataclass(frozen=True)
class SequenceFeatures:
    n_bursts: int
    hop_interval_s: float       # median gap between consecutive burst starts
    dwell_s: float              # median burst duration
    duty_cycle: float           # dwell / hop interval
    n_channels: int             # distinct centre frequencies
    freq_span_hz: float         # highest minus lowest channel centre


def burst_features(burst: Burst) -> BurstFeatures:
    """The four per-burst measurements, as a small feature record."""
    return BurstFeatures(burst.duration_s, burst.bandwidth_hz, burst.freq_hz, burst.snr_db)


def count_channels(freqs_hz, tolerance_hz: float) -> int:
    """Number of distinct channels: sort centre frequencies and start a new
    channel wherever the gap to the previous one exceeds `tolerance_hz`."""
    f = np.sort(np.asarray(freqs_hz, dtype=float))
    if f.size == 0:
        return 0
    return int(1 + np.sum(np.diff(f) > tolerance_hz))


def sequence_features(bursts: list[Burst],
                      channel_tolerance_hz: float | None = None) -> SequenceFeatures:
    """Timing and frequency-use features of one emitter's burst sequence.

    The median (not the mean) is used for interval and dwell so that one missed
    or split burst does not drag the estimate. `channel_tolerance_hz` defaults
    to half the median burst bandwidth: two bursts closer than that are taken
    to be on the same channel.
    """
    if len(bursts) < 2:
        raise ValueError("need at least two bursts to measure a sequence")
    bursts = sorted(bursts, key=lambda b: b.start_s)
    starts = np.array([b.start_s for b in bursts])
    freqs = np.array([b.freq_hz for b in bursts])

    hop_interval = float(np.median(np.diff(starts)))
    dwell = float(np.median([b.duration_s for b in bursts]))
    if channel_tolerance_hz is None:
        channel_tolerance_hz = 0.5 * float(np.median([b.bandwidth_hz for b in bursts]))

    return SequenceFeatures(
        n_bursts=len(bursts),
        hop_interval_s=hop_interval,
        dwell_s=dwell,
        duty_cycle=dwell / hop_interval,
        n_channels=count_channels(freqs, channel_tolerance_hz),
        freq_span_hz=float(freqs.max() - freqs.min()),
    )
