"""Spectrogram with detected burst boxes overlaid.

Scene: two illustrative hoppers + an illustrative microwave oven.
Run:  python -m scripts.plot_detections
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from magnull.dsp.detect import detect_bursts
from magnull.dsp.spectrogram import compute_spectrogram
from magnull.sources.simulator import FHSSConfig, OvenConfig, scene

FS = 20e6
FFT_SIZE = 1024
channels = np.linspace(-8e6, 8e6, 16)

iq, _truth = scene(FS, 0.1, [                      # truth unused: we plot detections only
    FHSSConfig(channels_hz=tuple(channels[channels < 0]), snr_db=15, label="A"),
    FHSSConfig(channels_hz=tuple(channels[channels > 0]), hop_interval_s=3e-3, duty=0.6,
               snr_db=10, label="B"),
    OvenConfig(),
], seed=0)

bursts = detect_bursts(iq, FS, fft_size=FFT_SIZE)
times, freqs, power_db = compute_spectrogram(iq, FS, fft_size=FFT_SIZE)

fig, ax = plt.subplots(figsize=(10, 6))
floor = np.median(power_db)
im = ax.imshow(power_db, aspect="auto", origin="lower", cmap="inferno",
               vmin=floor - 5, vmax=floor + 35,
               extent=[freqs[0] / 1e6, freqs[-1] / 1e6, times[0] * 1e3, times[-1] * 1e3])
for b in bursts:
    ax.add_patch(Rectangle((b.low_hz / 1e6, b.start_s * 1e3),
                           (b.high_hz - b.low_hz) / 1e6, b.duration_s * 1e3,
                           fill=False, edgecolor="cyan", linewidth=1))
ax.set_xlabel("Frequency offset (MHz)")
ax.set_ylabel("Time (ms)")
ax.set_title(f"{len(bursts)} bursts detected (CA-CFAR, Pfa 1e-6)")
fig.colorbar(im, label="Power (dB)")
plt.show()
