import numpy as np

def compute_spectrum(iq, sample_rate, fft_size=1024):
    """Power spectrum of one block of IQ. Returns (freqs_hz, power_db), 0 H in the centre."""

    block = iq[:fft_size]
    window = np.hanning(fft_size)                             #taper the edge to stop leakage

    spectrum = np.fft.fft(block * window)                     #how much signal at each spin speed
    spectrum = np.fft.fftshift(spectrum)                      #put -ve freq. left, 0Hz in the middle

    power = np.abs(spectrum) ** 2 / np.sum(window) ** 2       #normalise: a full-strength tone = 0db
    power_db  = 10 * np.log10(power + 1e-12)                  # +1e-12 avoids log(0)  

    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1 / sample_rate))

    return freqs, power_db