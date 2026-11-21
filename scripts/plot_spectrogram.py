import matplotlib.pyplot as plt
import numpy as np
from magnull.sources.simulator import hopping_signal
from magnull.dsp.spectrogram import compute_spectrogram

FS = 20e6
FFT_SIZE = 1024
channels = np.linspace(-8e6, 8e6, 16)
iq, hops = hopping_signal(FS, duration_s=0.1, hop_interval_s=5e-3, channels_hz=channels)

times, freqs, power_db = compute_spectrogram(iq, FS, fft_size=FFT_SIZE)

plt.imshow(power_db, aspect="auto", origin="lower", cmap="inferno", vmin=-60, vmax=0,
           extent=[freqs[0] / 1e6, freqs[-1] / 1e6, times[0] * 1e3, times[-1] * 1e3])
plt.xlabel("Frequency offset (MHz)")
plt.ylabel("Time (ms)")
plt.colorbar(label="Power (dB)")
plt.title(f"{len(hops)} hops, FFT size {FFT_SIZE}")
plt.show()