"""P5.6: clean-up of spurious bursts on real-receiver data.

H1 (supported on the Tampere recording): the receiver's DC artefact appears as
weak bursts at 0 Hz offset -> bursts confined to +/- dc_exclude_hz are dropped.
H2 (partly supported): one wide burst can come out of CFAR as several pieces in
the same rows -> co-timed, frequency-adjacent pieces of a wide burst are merged.
Both only in the real-receiver profile; the simulator profile is unchanged.
"""

import numpy as np

from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import (WIDEBAND_2G4, WIDEBAND_2G4_SDR, Burst, absorb_fragments,
                                drop_dc_bursts, params_for_source)
from magnull.sources.simulator import hopping_signal

FS = 120e6


def burst(t0, t1, f, bw, lo=None, hi=None, snr=10.0, cells=20):
    return Burst(t0, t1, f, bw, f - bw / 2 if lo is None else lo, f + bw / 2 if hi is None else hi,
                 -40.0, snr, cells, bw)


# ---------------------------------------------------------------- unit level

def test_dc_drop_removes_only_bursts_confined_to_the_dc_band():
    dc = burst(0, 1e-3, 0.0, 60e3, lo=-30e3, hi=30e3)
    crossing = burst(0, 1e-3, 100e3, 1e6)          # real signal that spans 0 Hz
    elsewhere = burst(0, 1e-3, 5e6, 500e3)
    assert drop_dc_bursts([dc, crossing, elsewhere], 50e3) == [crossing, elsewhere]
    assert drop_dc_bursts([dc], 0.0) == [dc]       # disabled


def test_fragments_of_a_wide_burst_merge_but_narrow_neighbours_do_not():
    left = burst(0, 2e-4, 12e6, 3e6)               # two wide pieces + a narrow sliver
    right = burst(0, 2e-4, 15.2e6, 3e6)
    sliver = burst(0, 2e-4, 14.6e6, 0.3e6)
    far = burst(0, 2e-4, 30e6, 0.3e6)              # same rows, far away: separate
    later = burst(1e-3, 1.2e-3, 13e6, 0.3e6)       # same band, later: separate
    n1, n2 = burst(0, 2e-4, -5e6, 0.5e6), burst(0, 2e-4, -4.4e6, 0.5e6)   # two narrow neighbours
    out = absorb_fragments([left, right, sliver, far, later, n1, n2], 2e6, 250e3)
    assert len(out) == 5
    merged = max(out, key=lambda b: b.bandwidth_hz)
    assert merged.freq_hz - merged.bandwidth_hz / 2 <= 10.5e6 and merged.freq_hz + merged.bandwidth_hz / 2 >= 16.7e6
    assert merged.n_cells == 60
    assert absorb_fragments([n1, n2], 2e6, 250e3) == [n1, n2]


def test_profiles_apply_cleanup_to_real_sources_only():
    assert params_for_source("simulator", 20e6) is WIDEBAND_2G4
    assert params_for_source("replay", 120e6) is WIDEBAND_2G4_SDR
    assert WIDEBAND_2G4.dc_exclude_hz == 0 and WIDEBAND_2G4.fragment_wide_hz is None


# ---------------------------------------------------------------- signal level

def confined(bs):
    return [b for b in bs if b.low_hz >= -50e3 and b.high_hz <= 50e3]


def test_dc_artefact_is_dropped_and_other_hops_kept():
    """A weak on/off carrier 5 kHz from DC (it survives the block-mean removal, as
    real LO leakage does) next to GFSK hops at +10 MHz."""
    iq, hops = hopping_signal(FS, 0.01, hop_interval_s=5e-3, channels_hz=(10e6,), snr_db=20, seed=4)
    t = np.arange(len(iq)) / FS
    iq = (iq + 0.4 * ((t % 2e-3) < 1e-3) * np.exp(2j * np.pi * 5e3 * t)).astype(np.complex64)
    plain = BlockDetector(FS, params=WIDEBAND_2G4).process(iq, 0.0).bursts
    clean = BlockDetector(FS, params=WIDEBAND_2G4_SDR).process(iq, 0.0).bursts
    assert confined(plain), "the artefact is detected without the exclusion"
    assert not confined(clean)
    for h in hops:
        assert any(b.start_s < h.end_s and b.end_s > h.start_s
                   and abs(b.freq_hz - h.freq_hz) < 0.5e6 for b in clean)


def test_a_hop_centred_on_dc_is_not_excluded():
    iq, hops = hopping_signal(FS, 0.01, hop_interval_s=5e-3, channels_hz=(0.0,), snr_db=20, seed=4)
    clean = BlockDetector(FS, params=WIDEBAND_2G4_SDR).process(iq, 0.0).bursts
    for h in hops:                                  # ~0.5 MHz wide: extends past +/-50 kHz
        assert any(b.start_s < h.end_s and b.end_s > h.start_s and b.bandwidth_hz > 300e3 for b in clean)


def wide_bursts(seed=1):
    """Four 6 MHz bursts (150 us) with uneven spectra -- a flat band plus three
    stronger sub-bands, like an OFDM burst with pilots -- at a level where the
    detector splits each one into several pieces."""
    rng = np.random.default_rng(seed)
    n = 1_200_000
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    length = int(150e-6 * FS)
    f = np.fft.fftfreq(length, 1 / FS)
    centres = (-10e6, 15e6, -30e6, 5e6)
    for start, f0 in zip((50_000, 300_000, 600_000, 900_000), centres):
        shape = (np.abs(f - f0) < 3e6).astype(float)
        for k in (-2.2e6, -0.4e6, 1.7e6):
            shape += 6 * (np.abs(f - (f0 + k)) < 120e3)
        x = rng.standard_normal(length) + 1j * rng.standard_normal(length)
        iq[start:start + length] += 1.2 * np.fft.ifft(np.fft.fft(x) * shape)
    return iq.astype(np.complex64), centres


def test_a_fragmenting_wide_burst_is_merged_back():
    iq, centres = wide_bursts()
    plain = BlockDetector(FS, params=WIDEBAND_2G4).process(iq, 0.0).bursts
    clean = BlockDetector(FS, params=WIDEBAND_2G4_SDR).process(iq, 0.0).bursts

    def pieces(bs, f0):
        return [b for b in bs if abs(b.freq_hz - f0) < 3e6]
    assert sum(len(pieces(plain, f0)) > 1 for f0 in centres) >= 3      # it does fragment
    for f0 in centres:                                                 # one >= 4 MHz burst each
        big = [b for b in pieces(clean, f0) if b.bandwidth_hz >= 4e6]
        assert len(big) == 1 and abs(big[0].freq_hz - f0) < 1e6
    assert len(clean) < len(plain)
