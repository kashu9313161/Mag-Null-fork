"""Burst detection on a spectrogram: CA-CFAR thresholding + connected components.

Input is only the spectrogram (from IQ). No simulator ground truth is used here.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from magnull.dsp.spectrogram import compute_spectrogram


@dataclass(frozen=True)
class Burst:
    """One detected transmission, measured from the spectrogram alone."""
    start_s: float
    end_s: float
    freq_hz: float          # centre of the measured 99 % power band
    bandwidth_hz: float     # measured 99 % occupied bandwidth
    low_hz: float           # lowest detected cell (CFAR extent)
    high_hz: float          # highest detected cell (CFAR extent)
    peak_power_db: float
    snr_db: float           # estimated in-band SNR
    n_cells: int

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def cfar_alpha(n_train: int, pfa: float) -> float:
    """CA-CFAR threshold multiplier for `n_train` training cells.

    Derivation (square-law detector, complex Gaussian noise):
      * Each noise cell's power X is exponential with mean mu: P(X > T) = exp(-T/mu).
      * CA-CFAR estimates mu by Z = (sum of N training cells) / N and thresholds at
        T = alpha * Z. Averaging over the (gamma-distributed) Z gives
            Pfa = E[exp(-alpha Z / mu)] = (1 + alpha / N) ** (-N)
      * Solving for alpha:  alpha = N * (Pfa ** (-1/N) - 1).
    As N -> infinity this tends to -ln(Pfa), the threshold if mu were known exactly;
    a finite N needs a slightly higher alpha to pay for the noisy estimate.
    """
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def ca_cfar(power_lin: np.ndarray, guard_bins: int = 24, train_bins: int = 16,
            train_rows: int = 2, pfa: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Cell-averaging CFAR over a spectrogram in LINEAR power (rows = time).

    For each cell, the noise level is the mean of the training cells: `train_bins`
    frequency bins on each side, just beyond `guard_bins` guard bins, taken over the
    cell's own row and `train_rows` rows above and below. The guard band spans every
    row of the window so a wide burst never leaks into its own noise estimate; it
    must be wider than half the widest burst you expect to detect.

    Why linear and not dB: CFAR averages noise power. The mean of dB values is a
    geometric mean, biased ~2.5 dB low for exponential noise, and the Pfa formula
    in `cfar_alpha` would no longer hold.

    Returns (detections, noise): a boolean mask and the per-cell noise estimate.
    """
    rows = 2 * train_rows + 1
    outer = (rows, 2 * (guard_bins + train_bins) + 1)
    inner = (rows, 2 * guard_bins + 1)
    # Frequency axis wraps (the FFT is circular); time axis reflects at the ends.
    modes = ("reflect", "wrap")
    outer_sum = ndimage.uniform_filter(power_lin, outer, mode=modes) * np.prod(outer)
    inner_sum = ndimage.uniform_filter(power_lin, inner, mode=modes) * np.prod(inner)

    n_train = rows * 2 * train_bins
    noise = (outer_sum - inner_sum) / n_train
    return power_lin > cfar_alpha(n_train, pfa) * noise, noise


def segment_bursts(detections: np.ndarray, power_lin: np.ndarray, noise: np.ndarray,
                   times_s: np.ndarray, freqs_hz: np.ndarray, block_s: float,
                   min_cells: int = 6, bridge_rows: int = 2,
                   bridge_bins: int = 1) -> list[Burst]:
    """Group detected cells into bursts and measure each one.

    Near the threshold a burst breaks into fragments (some cells fall below it).
    So the mask is first dilated by `bridge_rows` rows and `bridge_bins` bins
    purely to decide which cells belong together; the dilated mask is labelled
    with scipy.ndimage.label, and each label keeps only its originally detected
    cells. Bursts with fewer than `min_cells` detected cells are dropped: isolated
    noise crossings are 1-2 cells, real bursts are hundreds.
    """
    grow = np.ones((2 * bridge_rows + 1, 2 * bridge_bins + 1), dtype=bool)
    labels, _ = ndimage.label(ndimage.binary_dilation(detections, grow))
    labels[~detections] = 0                         # measure detected cells only
    bin_hz = freqs_hz[1] - freqs_hz[0]
    n_bins = len(freqs_hz)
    bursts = []

    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        blob = labels[sl] == k
        n_cells = int(blob.sum())
        if n_cells < min_cells:
            continue
        r0, r1 = sl[0].start, sl[0].stop
        c0, c1 = sl[1].start, sl[1].stop

        # One noise level per burst: the median CFAR estimate over its detected
        # cells. (Cells just outside a burst have the burst inside their own
        # training window, so their local estimates are inflated.)
        noise_level = float(np.median(noise[sl][blob]))
        excess = power_lin - noise_level

        # 99 % bandwidth from the excess power in a box padded on both sides,
        # because the weak spectral tails may sit below the CFAR threshold.
        pad = max(4, (c1 - c0) // 2)
        lo_c, hi_c = max(0, c0 - pad), min(n_bins, c1 + pad)
        profile = excess[r0:r1, lo_c:hi_c].sum(axis=0)
        cdf = np.maximum.accumulate(np.cumsum(profile)) / max(profile.sum(), 1e-30)
        lo = lo_c + int(np.searchsorted(cdf, 0.005))
        hi = lo_c + min(int(np.searchsorted(cdf, 0.995)), hi_c - lo_c - 1)
        bandwidth = (hi - lo + 1) * bin_hz

        # In-band SNR: signal power per row over noise power in the same band.
        # (The window's noise bandwidth scales both equally, so it cancels.)
        sig_per_row = excess[r0:r1, lo:hi + 1].sum() / (r1 - r0)
        noise_band = noise_level * (hi - lo + 1)
        snr = 10 * np.log10(max(sig_per_row / noise_band, 1e-12))

        bursts.append(Burst(
            start_s=float(times_s[r0] - block_s / 2),
            end_s=float(times_s[r1 - 1] + block_s / 2),
            freq_hz=float((freqs_hz[lo] + freqs_hz[hi]) / 2),
            bandwidth_hz=float(bandwidth),
            low_hz=float(freqs_hz[c0]),
            high_hz=float(freqs_hz[c1 - 1]),
            peak_power_db=float(10 * np.log10(power_lin[sl][blob].max())),
            snr_db=float(snr),
            n_cells=n_cells,
        ))
    return sorted(bursts, key=lambda b: b.start_s)


def detect_bursts(iq: np.ndarray, sample_rate: float, fft_size: int = 1024,
                  pfa: float = 1e-6, guard_bins: int = 24, train_bins: int = 16,
                  train_rows: int = 2, min_cells: int = 6) -> list[Burst]:
    """IQ in, bursts out: spectrogram -> linear power -> CA-CFAR -> segmentation."""
    times, freqs, power_db = compute_spectrogram(iq, sample_rate, fft_size=fft_size)
    power_lin = 10 ** (power_db / 10)
    detections, noise = ca_cfar(power_lin, guard_bins, train_bins, train_rows, pfa)
    return segment_bursts(detections, power_lin, noise, times, freqs,
                          block_s=fft_size / sample_rate, min_cells=min_cells)
