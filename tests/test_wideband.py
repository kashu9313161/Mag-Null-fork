"""Wideband detection fix: a burst much wider than the fine CFAR guard is found
as ONE burst by the two-pass detector. Scored against simulator truth."""

import numpy as np
import pytest

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import (ca_cfar, cfar_alpha, cfar_alpha_looks, detect_bursts,
                                wide_cfar)
from magnull.dsp.spectrogram import compute_spectrogram
from magnull.dsp.spectrum import compute_spectrum
from magnull.sources.simulator import FHSSConfig, OFDMConfig, OvenConfig, awgn, scene

FS = 20e6


def test_looks_formula_reduces_to_exponential_case():
    for n in (16, 64, 160):
        assert cfar_alpha_looks(n, 1e-6, 1) == pytest.approx(cfar_alpha(n, 1e-6), rel=1e-6)


def test_vectorised_spectrogram_matches_compute_spectrum():
    iq = awgn(4096, 1.0, np.random.default_rng(0))
    _, _, p = compute_spectrogram(iq, FS, 1024)
    for k in range(4):
        _, row = compute_spectrum(iq[k * 1024:(k + 1) * 1024], FS, 1024)
        np.testing.assert_allclose(p[k], row, atol=1e-9)


@pytest.mark.parametrize("snr_db", [15, 10])
def test_wide_ofdm_burst_is_one_burst(snr_db):
    cfg = OFDMConfig(bandwidth_hz=10e6, burst_s=2e-3, interval_s=10e-3, snr_db=snr_db)
    iq, truths = scene(FS, 0.03, [cfg], seed=3)
    truth = truths[0].bursts
    bursts = detect_bursts(iq, FS)
    assert len(bursts) == len(truth) == 3                     # one detection per OFDM burst
    for b, t in zip(bursts, truth):
        assert b.bandwidth_hz == pytest.approx(t.bandwidth_hz, rel=0.05)
        assert abs(b.freq_hz - t.freq_hz) < 100e3
        assert abs(b.start_s - t.start_s) < 2e-4 and abs(b.end_s - t.end_s) < 2e-4
        assert b.snr_db == pytest.approx(snr_db, abs=1.5)     # coarse noise used inside


def test_single_pass_alone_misses_or_splits_the_wide_burst():
    """Documents the bug the wide pass fixes (P3 single-pass behaviour)."""
    iq, truths = scene(FS, 0.03, [OFDMConfig(snr_db=15)], seed=3)
    old = detect_bursts(iq, FS, wide_factor=None)
    assert len(old) != len(truths[0].bursts) or any(b.bandwidth_hz < 5e6 for b in old)


def test_wide_pass_leaves_narrow_hops_and_the_oven_to_the_fine_pass():
    hop = FHSSConfig(channels_hz=tuple(np.linspace(-8e6, 8e6, 16)), snr_db=20)
    for cfg in (hop, OvenConfig()):
        iq, _ = scene(FS, 0.05, [cfg], seed=5)
        _, _, p = compute_spectrogram(iq, FS, 1024)
        wide, _ = wide_cfar(10 ** (p / 10))
        assert wide.sum() == 0


def test_wide_pass_false_alarms_stay_rare_in_noise():
    iq = awgn(int(FS * 0.2), 1.0, np.random.default_rng(9))
    _, _, p = compute_spectrogram(iq, FS, 1024)
    power = 10 ** (p / 10)
    wide, _ = wide_cfar(power)
    det, _ = ca_cfar(power)
    assert wide.sum() == 0                     # no wide region at all in 0.2 s of noise
    assert det.mean() < 1e-4


def test_oven_has_small_instantaneous_extent_and_hops_do_not():
    iq, _ = scene(FS, 0.06, [OvenConfig()], seed=4)
    oven = detect_bursts(iq, FS)
    assert oven and all(b.row_extent_hz / b.bandwidth_hz < 0.1 for b in oven)
    iq, _ = scene(FS, 0.03, [FHSSConfig(channels_hz=(-5e6, 0.0, 5e6), snr_db=15)], seed=4)
    hops = detect_bursts(iq, FS)
    assert hops and all(b.row_extent_hz / b.bandwidth_hz > 0.25 for b in hops)


def test_block_stitching_joins_a_burst_cut_by_the_block_edge():
    """A 4 ms hop straddling a 50 ms block edge comes out as one 4 ms burst."""
    cfg = FHSSConfig(channels_hz=(2e6,), hop_interval_s=10e-3, duty=0.4, start_offset_s=8e-3,
                     snr_db=15)                         # hop at 48-52 ms crosses 50 ms
    det = BlockDetector(FS)
    n = int(0.05 * FS)
    full, truths = scene(FS, 0.1, [cfg], seed=1)
    out = det.process(full[:n], 0.0).bursts + det.process(full[n:], 0.05).bursts + det.flush()
    edge = [b for b in out if b.start_s < 0.05 < b.end_s]
    assert len(edge) == 1
    assert edge[0].start_s == pytest.approx(0.048, abs=2e-4)
    assert edge[0].end_s == pytest.approx(0.052, abs=2e-4)
    assert len(out) == len(truths[0].bursts)


def test_streamed_scene_continues_hop_pattern_across_blocks():
    """Generating 2 x 50 ms blocks with t0 gives the same hops as one 100 ms call."""
    cfg = FHSSConfig(channels_hz=tuple(np.linspace(-8e6, 8e6, 16)), hop_interval_s=3e-3)
    _, whole = scene(FS, 0.1, [cfg], seed=0, pattern_seed=7)
    _, a = scene(FS, 0.05, [cfg], seed=1, pattern_seed=7)
    _, b = scene(FS, 0.05, [cfg], seed=2, t0_s=0.05, pattern_seed=7)
    joined = {(round(h.start_s, 6), h.freq_hz) for h in a[0].bursts + b[0].bursts}
    assert joined == {(round(h.start_s, 6), h.freq_hz) for h in whole[0].bursts}
