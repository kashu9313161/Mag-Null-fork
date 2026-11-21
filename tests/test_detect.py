"""Detection tests: CA-CFAR + burst segmentation, scored against simulator truth.

Ground truth is read here (tests are allowed to); detect_bursts never sees it.
"""

import numpy as np
import pytest

from magnull.dsp.detect import ca_cfar, cfar_alpha, detect_bursts, segment_bursts
from magnull.dsp.spectrogram import compute_spectrogram
from magnull.sources.simulator import FHSSConfig, OvenConfig, awgn, scene

FS = 20e6
FFT = 1024
BIN = FS / FFT                          # 19.5 kHz
BLOCK_S = FFT / FS                      # 51.2 us per spectrogram row
CHANNELS = tuple(np.linspace(-8e6, 8e6, 16))   # illustrative channel plan


def matches(truth, bursts):
    """For each true burst, the detected bursts that overlap it in time and whose
    centre lies inside its true band."""
    return [[b for b in bursts
             if b.start_s < t.end_s and b.end_s > t.start_s
             and abs(b.freq_hz - t.freq_hz) < t.bandwidth_hz / 2]
            for t in truth]


def detection_rate(truth, bursts):
    return float(np.mean([len(m) > 0 for m in matches(truth, bursts)]))


def false_alarm_rate(noise_iq, pfa):
    """Fraction of noise-only cells CFAR flags, plus the cell arrays."""
    times, freqs, power_db = compute_spectrogram(noise_iq, FS, fft_size=FFT)
    power = 10 ** (power_db / 10)
    det, noise = ca_cfar(power, pfa=pfa)
    return det, noise, power, times, freqs


def test_alpha_matches_known_limits():
    # Large N: alpha -> -ln(Pfa). Small N: alpha must be larger (noisier estimate).
    assert cfar_alpha(100_000, 1e-6) == pytest.approx(-np.log(1e-6), rel=1e-3)
    assert cfar_alpha(16, 1e-6) > cfar_alpha(160, 1e-6) > -np.log(1e-6)


def test_at_least_95_percent_of_hops_detected_at_20db():
    iq, truths = scene(FS, 0.2, [FHSSConfig(channels_hz=CHANNELS, snr_db=20)], seed=1)
    assert detection_rate(truths[0].bursts, detect_bursts(iq, FS)) >= 0.95


def test_noise_only_false_bursts_within_pfa_bound():
    """Bound derivation. Cells per second = FFT bins * rows per second.
    Expected false cells per second = Pfa * cells_per_s. A reported burst needs at
    least `min_cells` detected cells, so false bursts/s <= Pfa * cells_per_s / min_cells.
    A factor 2 allows for adjacent Hann-windowed bins being correlated, which makes
    the training average noisier than the independent-cell formula assumes
    (measured cell false-alarm rate here is about 1.2-1.5 x Pfa)."""
    pfa, min_cells, duration = 1e-3, 6, 0.2
    iq = awgn(int(duration * FS), 1.0, np.random.default_rng(7))
    det, noise, power, times, freqs = false_alarm_rate(iq, pfa)
    bursts = segment_bursts(det, power, noise, times, freqs, BLOCK_S, min_cells=min_cells)

    cells_per_s = FFT * (FS / FFT)
    bound = 2 * pfa * cells_per_s / min_cells
    assert len(bursts) / duration <= bound
    assert 0.5 * pfa < det.mean() < 2 * pfa          # cell-level rate tracks Pfa


def test_false_alarm_rate_stays_constant_when_noise_steps_up_10db():
    """The 'constant' in CFAR: the threshold follows the local noise level."""
    pfa, n = 1e-3, int(0.2 * FS)
    rng = np.random.default_rng(11)
    iq = np.concatenate([awgn(n // 2, 1.0, rng), awgn(n // 2, 10.0, rng)])
    det, _, power, _, _ = false_alarm_rate(iq, pfa)

    step = det.shape[0] // 2
    margin = 5                                     # rows whose training spans the step
    low, high = det[:step - margin].mean(), det[step + margin:].mean()
    assert 0.67 < high / low < 1.5

    # Contrast: a fixed threshold set for the quiet half floods in the loud half.
    fixed = np.quantile(power[:step - margin], 1 - pfa)
    assert (power[step + margin:] > fixed).mean() > 100 * pfa


def test_measured_bandwidth_centre_and_snr_match_truth():
    """Bandwidth tolerance 10 %: the 99 % edges are found to +/- 1 bin each, i.e.
    up to 2 bins = 39 kHz = 7.5 % of the 518 kHz truth, plus a little noise.
    Centre within 2 bins for the same reason. SNR within 1.5 dB: it is estimated
    from ~80 rows of noisy cells, and the measured spread at 20 dB is well inside."""
    iq, truths = scene(FS, 0.2, [FHSSConfig(channels_hz=CHANNELS, snr_db=20)], seed=2)
    truth = truths[0]
    hit = [max(m, key=lambda b: b.n_cells) for m in matches(truth.bursts, detect_bursts(iq, FS)) if m]

    true_bw = truth.params["occupied_bandwidth_hz"]
    assert np.median([b.bandwidth_hz for b in hit]) == pytest.approx(true_bw, rel=0.10)
    errors = [abs(b.freq_hz - t.freq_hz) for b, t in zip(hit, truth.bursts)]
    assert max(errors) < 2 * BIN
    assert np.median([b.snr_db for b in hit]) == pytest.approx(20, abs=1.5)
    # Carson's rule is a looser upper estimate for this narrow-deviation GFSK.
    assert truth.params["carson_bandwidth_hz"] > true_bw


def test_two_simultaneous_emitters_are_both_detected():
    low = tuple(c for c in CHANNELS if c < 0)
    high = tuple(c for c in CHANNELS if c > 0)
    iq, truths = scene(FS, 0.2, [
        FHSSConfig(channels_hz=low, hop_interval_s=5e-3, snr_db=15, label="A"),
        FHSSConfig(channels_hz=high, hop_interval_s=3e-3, duty=0.6, snr_db=15, label="B"),
    ], seed=3)
    bursts = detect_bursts(iq, FS)
    for truth in truths:
        assert detection_rate(truth.bursts, bursts) >= 0.95, truth.label


def test_microwave_oven_is_detected_as_bursts():
    """Every 50 Hz on-period should produce a burst that covers most of it."""
    iq, truths = scene(FS, 0.2, [OvenConfig()], seed=4)
    bursts = detect_bursts(iq, FS)
    for t in truths[0].bursts:
        overlapping = [b for b in bursts if b.start_s < t.end_s and b.end_s > t.start_s]
        assert overlapping, f"no burst during on-period at {t.start_s:.3f} s"
        covered = max(min(b.end_s, t.end_s) - max(b.start_s, t.start_s) for b in overlapping)
        assert covered > 0.8 * (t.end_s - t.start_s)
