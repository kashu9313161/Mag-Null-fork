import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def compute_spectrogram(iq, sample_rate, fft_size=1024, step=None):
    """Short-time FFT: one spectrum per block of samples, stacked over time.

    Each row is exactly what `compute_spectrum` gives for that block (Hann window,
    normalised so a full-scale tone is 0 dB), computed for all blocks in one
    vectorised FFT instead of a Python loop.
    Returns (times_s, freqs_hz, power_db), with power_db shaped (n_blocks, fft_size).
    """
    step = step or fft_size
    iq = np.asarray(iq)
    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1 / sample_rate))
    if len(iq) < fft_size:
        return np.empty(0), freqs, np.empty((0, fft_size))
    frames = sliding_window_view(iq, fft_size)[::step]
    starts = np.arange(frames.shape[0]) * step
    window = np.hanning(fft_size)
    spectrum = np.fft.fftshift(np.fft.fft(frames * window, axis=1), axes=1)
    power = np.abs(spectrum) ** 2 / np.sum(window) ** 2
    times = (starts + fft_size / 2) / sample_rate
    return times, freqs, 10 * np.log10(power + 1e-12)


def estimate_noise_floor(power_db, percentile=20):
    """Per-bin noise floor: the level each frequency bin sits at when nothing is transmitting.

    A hopping signal only occupies any one bin briefly, so a low percentile over
    time ignores the bursts and reports the background."""
    return np.percentile(power_db, percentile, axis=0)
