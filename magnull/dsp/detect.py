"""Burst detection on a spectrogram: CA-CFAR thresholding + connected components.

Input is only the spectrogram (from IQ). No simulator ground truth is used here.

Two CFAR passes (P5): the fine pass has guard bands sized for narrow hops, so a
burst wider than twice its guard puts its own energy in the training cells and
masks itself (only its edges cross the threshold). A second pass runs on a
coarser frequency grid (adjacent bins summed) with a wide guard; regions it finds
that are too wide for the fine pass are merged into the detection mask, and the
noise estimate inside them is taken from the coarse pass.
"""

from dataclasses import dataclass, replace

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


@dataclass(frozen=True)
class BinParams:
    """DetectorParams converted to cells for one sample rate and FFT size."""
    fft_size: int
    guard_bins: int
    train_bins: int
    train_rows: int
    min_cells: int
    bridge_rows: int
    bridge_bins: int
    wide_factor: int | None
    wide_guard_bins: int
    wide_train_bins: int


@dataclass(frozen=True)
class DetectorParams:
    """Detector settings in physical units (Hz and seconds), not FFT bins.

    A bin is fs / N wide and a spectrogram row lasts N / fs, so a width given in
    bins means something different at every sample rate. Stating the widths in Hz
    and seconds ties them to the signals being looked for; `in_bins` converts them
    for whatever sample rate the source delivers.

    Minimum burst size is a time-bandwidth AREA in Hz*s. One FFT cell is
    (fs / N) Hz x (N / fs) s = exactly 1 Hz*s at any rate, so "6 cells" and
    "6 Hz*s" are the same rule -- which is also why the noise false-alarm
    statistics (counted per cell) do not change with the FFT size.
    """
    name: str
    target_bin_hz: float        # FFT size is the power of two closest to fs / this
    guard_hz: float             # fine CFAR guard on each side
    train_hz: float             # fine CFAR training band on each side
    train_time_s: float         # training rows above and below
    min_area_hz_s: float        # smallest burst kept (time-bandwidth area)
    bridge_time_s: float        # fragment bridging, time
    bridge_hz: float            # fragment bridging, frequency
    wide_bin_hz: float | None   # coarse bin of the wide pass; None disables it
    wide_guard_hz: float
    wide_train_hz: float
    pfa: float = 1e-6
    # Real-receiver clean-up (0 / None = off; the simulator needs neither):
    dc_exclude_hz: float = 0.0           # drop bursts confined to +/- this around 0 Hz
    fragment_wide_hz: float | None = None  # bursts at least this wide absorb fragments...
    fragment_gap_hz: float = 0.0         # ...that overlap them in time and lie within this

    def fft_size(self, sample_rate_hz: float) -> int:
        return int(2 ** max(8, round(np.log2(sample_rate_hz / self.target_bin_hz))))

    def in_bins(self, sample_rate_hz: float, fft_size: int | None = None) -> BinParams:
        n = fft_size or self.fft_size(sample_rate_hz)
        bin_hz, row_s = sample_rate_hz / n, n / sample_rate_hz

        def cells(x: float, unit: float) -> int:
            return max(1, int(round(x / unit)))

        factor = None
        if self.wide_bin_hz:
            # Coarse bins must tile the FFT exactly: nearest power-of-two factor.
            factor = int(2 ** max(1, round(np.log2(self.wide_bin_hz / bin_hz))))
            factor = factor if n % factor == 0 else None
        coarse_hz = bin_hz * (factor or 1)
        return BinParams(
            fft_size=n,
            guard_bins=cells(self.guard_hz, bin_hz),
            train_bins=cells(self.train_hz, bin_hz),
            train_rows=cells(self.train_time_s, row_s),
            min_cells=cells(self.min_area_hz_s, bin_hz * row_s),
            bridge_rows=cells(self.bridge_time_s, row_s),
            bridge_bins=cells(self.bridge_hz, bin_hz),
            wide_factor=factor,
            wide_guard_bins=cells(self.wide_guard_hz, coarse_hz),
            wide_train_bins=cells(self.wide_train_hz, coarse_hz))


# 2.4 GHz-band profile. These are the P3/P5 bin defaults (guard 24, train 16,
# 2 training rows, min 6 cells, wide pass 16 bins / guard 20 / train 6) at
# 20 MS/s with a 1024-point FFT -- the settings every simulator test was tuned
# and validated with -- written in Hz and seconds. They are sized for the
# simulator's ILLUSTRATIVE emitters (~0.5 MHz hops, ms-long bursts, ~10 MHz OFDM).
WIDEBAND_2G4 = DetectorParams(
    name="wideband 2.4 GHz", target_bin_hz=20e6 / 1024,
    guard_hz=468_750.0, train_hz=312_500.0, train_time_s=102.4e-6,
    min_area_hz_s=6.0, bridge_time_s=102.4e-6, bridge_hz=20e6 / 1024,
    wide_bin_hz=312_500.0, wide_guard_hz=6.25e6, wide_train_hz=1.875e6)

# Narrowband profile for the RTL-SDR (2.4 MS/s). These are the same bin defaults
# at 2.4 MS/s with a 1024-point FFT, i.e. exactly what P4.5 ran, carried over in
# physical units so RTL-SDR behaviour is unchanged. Not tuned to any signal.
NARROWBAND = DetectorParams(
    name="narrowband (RTL-SDR)", target_bin_hz=2.4e6 / 1024,
    guard_hz=56_250.0, train_hz=37_500.0, train_time_s=2 * 1024 / 2.4e6,
    min_area_hz_s=6.0, bridge_time_s=2 * 1024 / 2.4e6, bridge_hz=2.4e6 / 1024,
    wide_bin_hz=37_500.0, wide_guard_hz=750_000.0, wide_train_hz=225_000.0)


# The 2.4 GHz profile for REAL receivers (recordings, SDRs). Same widths, plus
# two clean-up steps motivated by the Tampere recording (P5.6, see
# docs/results/p5_6_diagnosis.md):
#  * dc_exclude_hz: a receiver's own LO leakage / DC offset shows up as weak
#    "bursts" at exactly 0 Hz offset. Bursts whose whole detected extent lies
#    within +/-50 kHz are dropped (90 % of those on the recording reached at most
#    44 kHz). A real signal that merely crosses 0 Hz is wider and is kept.
#  * fragment_*: the fine CFAR pass can split one wide burst into narrow pieces
#    in the same rows; pieces overlapping a >= 2 MHz burst in time and lying
#    within 250 kHz of its band are absorbed into it. 2 MHz matches the
#    ILLUSTRATIVE wideband threshold in tracking.profile.
WIDEBAND_2G4_SDR = replace(WIDEBAND_2G4, name="wideband 2.4 GHz (real receiver)",
                           dc_exclude_hz=50e3, fragment_wide_hz=2e6, fragment_gap_hz=250e3)


def params_for_source(kind: str, sample_rate_hz: float) -> DetectorParams:
    """Profile by sample rate, with the real-receiver clean-up for anything that is
    not the simulator (which has no DC artefact)."""
    params = params_for_rate(sample_rate_hz)
    return WIDEBAND_2G4_SDR if params is WIDEBAND_2G4 and kind != "simulator" else params


def drop_dc_bursts(bursts: list["Burst"], half_width_hz: float) -> list["Burst"]:
    """Remove bursts whose whole detected extent lies within +/-half_width_hz of
    0 Hz offset (the receiver's DC / LO-leakage artefact). 0 disables it."""
    if half_width_hz <= 0:
        return bursts
    return [b for b in bursts if not (b.low_hz >= -half_width_hz and b.high_hz <= half_width_hz)]


def absorb_fragments(bursts: list["Burst"], wide_hz: float | None,
                     gap_hz: float) -> list["Burst"]:
    """Merge the pieces of one wide burst back into a single burst.

    Two bursts are joined when they overlap in time, their bands (measured band
    or detected extent, whichever is wider) are within `gap_hz` of each other,
    and at least one of them is `wide_hz` or wider. Joining is transitive, so a
    wide burst split into several wide and narrow pieces becomes one burst. Two
    narrow bursts are never joined to each other: simultaneous narrow emitters
    on neighbouring channels stay separate.

    The merged burst spans the union in time and frequency; its centre and
    bandwidth describe that union, and its SNR is the cell-weighted mean.
    """
    if not wide_hz or not any(b.bandwidth_hz >= wide_hz for b in bursts):
        return bursts

    def band(b):
        return (min(b.low_hz, b.freq_hz - b.bandwidth_hz / 2),
                max(b.high_hz, b.freq_hz + b.bandwidth_hz / 2))

    parent = list(range(len(bursts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(bursts):
        for j in range(i + 1, len(bursts)):
            b = bursts[j]
            if max(a.bandwidth_hz, b.bandwidth_hz) < wide_hz:
                continue
            (alo, ahi), (blo, bhi) = band(a), band(b)
            if a.start_s < b.end_s and b.start_s < a.end_s and blo <= ahi + gap_hz and alo <= bhi + gap_hz:
                parent[root(j)] = root(i)

    groups: dict[int, list[Burst]] = {}
    for i, b in enumerate(bursts):
        groups.setdefault(root(i), []).append(b)
    out = []
    for g in groups.values():
        if len(g) == 1:
            out.append(g[0])
            continue
        lo = min(band(b)[0] for b in g)
        hi = max(band(b)[1] for b in g)
        cells = sum(b.n_cells for b in g)
        snr = 10 * np.log10(sum(b.n_cells * 10 ** (b.snr_db / 10) for b in g) / cells)
        out.append(replace(max(g, key=lambda b: b.bandwidth_hz),
                           start_s=min(b.start_s for b in g), end_s=max(b.end_s for b in g),
                           freq_hz=(lo + hi) / 2, bandwidth_hz=hi - lo,
                           low_hz=min(b.low_hz for b in g), high_hz=max(b.high_hz for b in g),
                           peak_power_db=max(b.peak_power_db for b in g), snr_db=float(snr),
                           n_cells=cells, row_extent_hz=max(b.row_extent_hz for b in g)))
    return sorted(out, key=lambda b: b.start_s)


def params_for_rate(sample_rate_hz: float) -> DetectorParams:
    """Wide captures (>= 10 MS/s: the simulator and 2.4 GHz recordings) use the
    2.4 GHz profile; narrow ones (the RTL-SDR's 2.4 MS/s) the narrowband one."""
    return WIDEBAND_2G4 if sample_rate_hz >= 10e6 else NARROWBAND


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
                 wide_factor: int | None = 16, wide_guard_bins: int = 20,
                 wide_train_bins: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Fine CA-CFAR plus (unless wide_factor is None) the wide pass, merged.

    Inside wide regions the fine noise estimate is inflated by the burst itself,
    so it is replaced there by the coarse estimate.
    """
    det, noise = ca_cfar(power_lin, guard_bins, train_bins, train_rows, pfa)
    if wide_factor is None or power_lin.shape[1] % wide_factor:
        return det, noise
    wide, wide_noise = wide_cfar(power_lin, factor=wide_factor, guard_bins=wide_guard_bins,
                                 train_bins=wide_train_bins, train_rows=train_rows,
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
