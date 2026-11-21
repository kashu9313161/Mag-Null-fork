import numpy as np
from magnull.sources.simulator import hopping_signal
from magnull.dsp.spectrogram import compute_spectrogram, estimate_noise_floor

FS = 20e6
BIN = FS / 1024
CHANNELS = np.linspace(-8e6, 8e6, 16)


def make():
    iq, hops = hopping_signal(FS, 0.1, 5e-3, CHANNELS)
    times, freqs, power_db = compute_spectrogram(iq, FS, fft_size=1024)
    return hops, times, freqs, power_db


def test_every_hop_appears_at_the_right_time_and_frequency():
    hops, times, freqs, power_db = make()
    for hop in hops:
        row = np.argmin(np.abs(times - (hop.start_s + 2e-3)))   # middle of the 4 ms burst
        # GFSK spreads the burst, so the peak bin can sit anywhere inside its band.
        assert abs(freqs[np.argmax(power_db[row])] - hop.freq_hz) < hop.bandwidth_hz / 2


def test_noise_floor_is_not_raised_by_the_bursts():
    _, _, freqs, power_db = make()
    floor = estimate_noise_floor(power_db)
    channel_bins = [np.argmin(np.abs(freqs - c)) for c in CHANNELS]
    empty_bins = [i for i in range(len(freqs))
                  if min(abs(i - c) for c in channel_bins) > 20]   # beyond the ~27-bin-wide bursts
    assert abs(floor[channel_bins].mean() - floor[empty_bins].mean()) < 2