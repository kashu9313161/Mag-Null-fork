import numpy as np

def tone(freq_hz, sample_rate, n_samples, snr_db=None):
    """A single complex tone at freq_hz offset from centre, optionally with noise."""
    n = np.arange(n_samples)                        #sample indices 0, 1, 2, ...
    t = n / sample_rate                             # time of each sample in sec..
    iq = np.exp(1j * 2 * np.pi * freq_hz * t)       #point rotating around the unit circle

    if snr_db is not None:                           #snr = signal power / noise power ratio
        noise_power = 10 ** (-snr_db /10)            # signal power is 1, so this sets the SNR
        noise = np.sqrt(noise_power /2) *(
            np.random.randn(n_samples) +1j * np.random.randn(n_samples))
        iq += noise

    return iq.astype(np.complex64)                    # what real SDRs deliver