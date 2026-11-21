"""Probability of detection vs in-band SNR for one illustrative GFSK hopper.

For each SNR, several seeds of a 0.1 s scene are simulated; a true hop counts as
detected if some detected burst overlaps it in time and has its centre inside
the hop's true band. False bursts are detections that match no true hop.
Run:  python -m scripts.pd_vs_snr
"""

import numpy as np

from magnull.dsp.detect import detect_bursts
from magnull.sources.simulator import FHSSConfig, scene

FS = 20e6
CHANNELS = tuple(np.linspace(-8e6, 8e6, 16))
SEEDS = range(5)
DURATION_S = 0.1


def overlaps(b, t):
    return (b.start_s < t.end_s and b.end_s > t.start_s
            and abs(b.freq_hz - t.freq_hz) < t.bandwidth_hz / 2)


print(f"{'SNR (dB)':>8} | {'hops':>5} | {'Pd':>6} | {'false bursts/s':>14}")
print("-" * 44)
for snr in range(-5, 21):
    hops = hit = false = 0
    for seed in SEEDS:
        iq, truths = scene(FS, DURATION_S, [FHSSConfig(channels_hz=CHANNELS, snr_db=snr)],
                           seed=seed)
        truth = truths[0].bursts
        bursts = detect_bursts(iq, FS)
        hops += len(truth)
        hit += sum(any(overlaps(b, t) for b in bursts) for t in truth)
        false += sum(not any(overlaps(b, t) for t in truth) for b in bursts)
    rate = false / (DURATION_S * len(SEEDS))
    print(f"{snr:>8} | {hops:>5} | {hit / hops:>6.2f} | {rate:>14.1f}")
