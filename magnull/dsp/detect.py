"""Burst detection on a spectrogram: CA-CFAR thresholding + connected components.

Input is only the spectrogram (from IQ). No simulator ground truth is used here.

Two CFAR passes (P5): the fine pass has guard bands sized for narrow hops, so a
burst wider than twice its guard puts its own energy in the training cells and
masks itself (only its edges cross the threshold). A second pass runs on a
coarser frequency grid (adjacent bins summed) with a wide guard; regions it finds
that are too wide for the fine pass are merged into the detection mask, and the
noise estimate inside them is taken from the coarse pass.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.stats import f as f_dist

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
    row_extent_hz: float = 0.0  # median per-row width of the detected cells (the
                                # instantaneous extent): about the bandwidth for a hop
                                # or OFDM burst, far smaller for a sweeping carrier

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


def cfar_alpha_looks(n_train: int, pfa: float, looks: float) -> float:
    """CA-CFAR multiplier when each cell is the sum of `looks` independent
    exponential cells (a Gamma(looks) variable), e.g. after summing adjacent bins.

    Cell X ~ Gamma(L, mu); the training mean is Z = S / N with S ~ Gamma(N L, mu).
    X > alpha Z  <=>  (X / L) / (S / (N L)) > alpha, and that ratio is
    F-distributed with (2L, 2NL) degrees of freedom, so alpha = F.isf(Pfa, 2L, 2NL).
    For L = 1 this equals `cfar_alpha` (checked in the tests).
    """
    return float(f_dist.isf(pfa, 2 * looks, 2 * n_train * looks))


def ca_cfar(power_lin: np.ndarray, guard_bins: int = 24, train_bins: int = 16,
            train_rows: int = 2, pfa: float = 1e-6,
            looks: float = 1) -> tuple[np.ndarray, np.ndarray]:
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
    alpha = cfar_alpha(n_train, pfa) if looks == 1 else cfar_alpha_looks(n_train, pfa, looks)
    return power_lin > alpha * noise, noise


HANN_ENBW_BINS = 1.5    # equivalent noise bandwidth of a Hann window, in FFT bins


def wide_cfar(power_lin: np.ndarray, factor: int = 16, guard_bins: int = 20,
              train_bins: int = 6, train_rows: int = 2, pfa: float = 1e-6,
              min_width_bins: int = 49) -> tuple[np.ndarray, np.ndarray]:
    """Coarse-resolution CFAR pass for bursts too wide for the fine pass.

    Sums `factor` adjacent bins (16 x 19.5 kHz = 312.5 kHz at 20 MS/s), runs CA-CFAR
    with a guard of `guard_bins` coarse bins (6.25 MHz at 20 MS/s, so bursts up to
    ~12 MHz do not mask themselves), and keeps only connected regions at least
    `min_width_bins` FINE bins wide: by default just wider than the fine pass can
    handle (2 x 24 guard bins). Narrow hops are left to the fine pass.

    A Hann window correlates neighbouring bins, so a sum of `factor` bins behaves
    like about factor / 1.5 independent looks (its equivalent noise bandwidth);
    that effective number sets the threshold through `cfar_alpha_looks`.

    Returns (wide_mask, coarse_noise) on the FINE grid; coarse_noise is the coarse
    noise estimate divided back to per-fine-bin power.
    """
    n_rows, n_bins = power_lin.shape
    if n_bins % factor:
        raise ValueError("fft size must be a multiple of the coarse factor")
    coarse = power_lin.reshape(n_rows, n_bins // factor, factor).sum(axis=2)
    det, noise = ca_cfar(coarse, guard_bins, train_bins, train_rows, pfa,
                         looks=factor / HANN_ENBW_BINS)
    labels, n = ndimage.label(det)
    keep = np.zeros(n + 1, dtype=bool)
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        # Judge width per row, not by the bounding box: a narrow carrier sweeping
        # across several MHz has a wide box but is narrow at any instant.
        blob = labels[sl] == k
        widths = blob.sum(axis=1)
        if np.median(widths[widths > 0]) * factor >= min_width_bins:
            keep[k] = True
    wide = keep[labels]
    return np.repeat(wide, factor, axis=1), np.repeat(noise / factor, factor, axis=1)


def detect_cells(power_lin: np.ndarray, guard_bins: int = 24, train_bins: int = 16,
                 train_rows: int = 2, pfa: float = 1e-6,
                 wide_factor: int | None = 16) -> tuple[np.ndarray, np.ndarray]:
    """Fine CA-CFAR plus (unless wide_factor is None) the wide pass, merged.

    Inside wide regions the fine noise estimate is inflated by the burst itself,
    so it is replaced there by the coarse estimate.
    """
    det, noise = ca_cfar(power_lin, guard_bins, train_bins, train_rows, pfa)
    if wide_factor is None or power_lin.shape[1] % wide_factor:
        return det, noise
    wide, wide_noise = wide_cfar(power_lin, factor=wide_factor, train_rows=train_rows,
                                 pfa=pfa, min_width_bins=2 * guard_bins + 1)
    return det | wide, np.where(wide, wide_noise, noise)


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
        snr = 10 * np.log10(max(sig_per_row / max(noise_band, 1e-30), 1e-12))

        # Instantaneous extent: per row, highest minus lowest detected column.
        cols = np.arange(c0, c1)[None, :]
        rows_hit = blob.any(axis=1)
        hi_col = np.where(blob, cols, -1).max(axis=1)[rows_hit]
        lo_col = np.where(blob, cols, n_bins).min(axis=1)[rows_hit]
        row_extent = float(np.median(hi_col - lo_col + 1)) * bin_hz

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
            row_extent_hz=row_extent,
        ))
    return sorted(bursts, key=lambda b: b.start_s)


def detect_bursts(iq: np.ndarray, sample_rate: float, fft_size: int = 1024,
                  pfa: float = 1e-6, guard_bins: int = 24, train_bins: int = 16,
                  train_rows: int = 2, min_cells: int = 6,
                  wide_factor: int | None = 16) -> list[Burst]:
    """IQ in, bursts out: spectrogram -> linear power -> two-pass CFAR -> segmentation.

    `wide_factor=None` disables the wide pass (the P3 single-pass behaviour)."""
    times, freqs, power_db = compute_spectrogram(iq, sample_rate, fft_size=fft_size)
    power_lin = 10 ** (power_db / 10)
    detections, noise = detect_cells(power_lin, guard_bins, train_bins, train_rows, pfa,
                                     wide_factor)
    return segment_bursts(detections, power_lin, noise, times, freqs,
                          block_s=fft_size / sample_rate, min_cells=min_cells)
