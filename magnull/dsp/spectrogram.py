import numpy as np
from magnull.dsp.spectrum import compute_spectrum

def compute_spectrogram(iq, sample_rate, fft_size=1024, step=None):
    """Short-time FFT: one spectrum per block of samples, stacked over time.
    Returns (times_s, freqs_hz, power_db), with power_db shaped (n_blocks, fft_size)."""

    step = step or fft_size 
    starts = range(0, len(iq) - fft_size + 1, step)

    rows = [compute_spectrum(iq[s:s + fft_size], sample_rate, fft_size)[1] for s in starts]
    times = np.array([(s + fft_size / 2) / sample_rate for s in starts])
    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1 / sample_rate))
    return times, freqs, np.array(rows)

def estimate_noise_floor(power_db, percentile=20):
    """Per-bin noise floor: the level each frequency bin sits at when nothing bin sits at when noting is transmitting.
     
    A hopping signal only occupies any one bin briefly, so a low percentile over time ignore the bursts and reports the background. """
    return np.percentile(power_db, percentile, axis=0)