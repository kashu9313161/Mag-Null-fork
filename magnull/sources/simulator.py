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

def hopping_signal(sample_rate, duration_s, hop_interval_s, channels_hz,
                   duty=0.8, snr_db=20, seed=0):
    """A frequency-hopping transmitter: jumps between channels in a pseudorandom order.

    Returns (iq, hops). `hops` is the ground truth: a list of (start_time_s, freq_hz).
    """
    rng = np.random.default_rng(seed)
    n_total = int(duration_s * sample_rate)
    n_hop = int(hop_interval_s * sample_rate)     # samples per hop
    n_on = int(n_hop * duty)                      # transmitter is on for part of each hop

    iq = np.zeros(n_total, dtype=np.complex64)
    hops = []
    t_on = np.arange(n_on) / sample_rate

    for start in range(0, n_total - n_on + 1, n_hop):
        f = rng.choice(channels_hz)               # pick the next channel
        iq[start:start + n_on] = np.exp(1j * 2 * np.pi * f * t_on)
        hops.append((start / sample_rate, float(f)))

    noise_power = 10 ** (-snr_db / 10)
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total))
    iq += noise.astype(np.complex64)
    return iq, hops