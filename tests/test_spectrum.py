import numpy as np
from magnull.sources.simulator import tone
from magnull.dsp.spectrum import compute_spectrum

FS = 20e6
BIN = FS / 1024                 #one bin's width; the peak can only be this precise

def peak_freq(freq_hz):
    iq = tone(freq_hz, FS, 1024)
    freqs, power_db = compute_spectrum(iq, FS)
    return freqs[np.argmax(power_db)]

def test_tone_appears_at_its_frequency():
    assert abs(peak_freq(2e6) -2e6) < BIN
    
def test_negative_frequency_apears_on_the_left():
    assert abs(peak_freq(-3e6) - (-3e6)) < BIN

def test_tone_above_nyquist_aliases():
    assert abs(peak_freq(12e6) - (-8e6)) < BIN

def test_full_strength_tone_is_near_zero_db():
    _, power_db = compute_spectrum(tone(2e6, FS, 1024), FS)
    assert -2 < power_db.max() < 0.5
