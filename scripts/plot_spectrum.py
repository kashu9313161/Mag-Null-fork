import matplotlib.pyplot as plt
from magnull.sources.simulator import tone
from magnull.dsp.spectrum import compute_spectrum

FS = 20e6
iq = tone(2e6, FS, 1024, snr_db=20)
freqs, power_db = compute_spectrum(iq, FS)

plt.plot(freqs / 1e6, power_db)
plt.xlabel("Frequency offset (MHz)")
plt.ylabel("Power (dB)")
plt.grid(True)
plt.show()