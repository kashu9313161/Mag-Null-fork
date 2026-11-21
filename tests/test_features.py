"""Feature tests: features from detected bursts vs simulator ground truth."""

import numpy as np
import pytest

from magnull.dsp.detect import Burst, detect_bursts
from magnull.dsp.features import burst_features, count_channels, sequence_features
from magnull.sources.simulator import FHSSConfig, scene

FS = 20e6
BIN = FS / 1024
BLOCK_S = 1024 / FS
CHANNELS = tuple(np.linspace(-8e6, 8e6, 16))   # illustrative channel plan


@pytest.fixture(scope="module")
def measured():
    iq, truths = scene(FS, 0.3, [FHSSConfig(channels_hz=CHANNELS, snr_db=20)], seed=5)
    bursts = detect_bursts(iq, FS)
    return sequence_features(bursts), truths[0]


def test_hop_interval_within_5_percent(measured):
    feats, truth = measured
    assert feats.hop_interval_s == pytest.approx(truth.params["hop_interval_s"], rel=0.05)


def test_dwell_and_duty_cycle(measured):
    # Burst edges are known to one spectrogram row (51.2 us) each: 2.6 % of 4 ms.
    feats, truth = measured
    assert feats.dwell_s == pytest.approx(truth.params["dwell_s"], abs=2 * BLOCK_S)
    true_duty = truth.params["dwell_s"] / truth.params["hop_interval_s"]
    assert feats.duty_cycle == pytest.approx(true_duty, rel=0.05)


def test_channel_count_and_span(measured):
    feats, truth = measured
    used = sorted({b.freq_hz for b in truth.bursts})       # channels actually visited
    assert feats.n_channels == len(used)
    assert feats.freq_span_hz == pytest.approx(used[-1] - used[0], abs=2 * BIN)


def test_burst_features_copy_the_measurements():
    b = Burst(0.0, 0.004, 1e6, 5e5, 0.8e6, 1.2e6, -10.0, 18.0, 300)
    f = burst_features(b)
    assert (f.duration_s, f.bandwidth_hz, f.freq_hz, f.snr_db) == (0.004, 5e5, 1e6, 18.0)


def test_count_channels_groups_nearby_frequencies():
    assert count_channels([1e6, 1.01e6, 2e6, 2.02e6, 5e6], tolerance_hz=50e3) == 3
    assert count_channels([], tolerance_hz=1.0) == 0


def test_sequence_needs_two_bursts():
    with pytest.raises(ValueError):
        sequence_features([Burst(0.0, 0.004, 1e6, 5e5, 0.8e6, 1.2e6, -10.0, 18.0, 300)])
