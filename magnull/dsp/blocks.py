"""Block-by-block burst detection for a continuous stream, with edge stitching.

The live pipeline processes IQ in blocks. A burst that straddles a block edge
would be detected twice, as two short fragments, which corrupts its duration and
start time -- exactly the features the tracker associates on. So a burst that
touches the end of a block is held back; if the next block opens with a burst on
the same frequency, the two pieces are joined into one burst. A held burst that
is not continued is released unchanged. Cost: such bursts arrive one block late.

Input is IQ only (CLAUDE.md rule 1). Times out are stream time (block start t0 +
time inside the block).
"""

from dataclasses import dataclass, replace

import numpy as np

from magnull.dsp.detect import (Burst, DetectorParams, absorb_fragments, detect_cells, drop_dc_bursts,
                                params_for_rate, segment_bursts)
from magnull.dsp.spectrogram import compute_spectrogram


@dataclass
class BlockResult:
    times_s: np.ndarray       # stream time of each spectrogram row
    freqs_hz: np.ndarray      # offset of each bin from the tuned centre
    power_lin: np.ndarray     # (rows, bins) linear power
    power_db: np.ndarray
    bursts: list[Burst]       # stream-time bursts ready for tracking (stitched)
    row_dt_s: float


def _join(a: Burst, b: Burst) -> Burst:
    """Merge two fragments of one transmission (a before b)."""
    na, nb = a.n_cells, b.n_cells
    return replace(
        a, end_s=b.end_s, bandwidth_hz=max(a.bandwidth_hz, b.bandwidth_hz),
        low_hz=min(a.low_hz, b.low_hz), high_hz=max(a.high_hz, b.high_hz),
        peak_power_db=max(a.peak_power_db, b.peak_power_db),
        snr_db=float(10 * np.log10((na * 10 ** (a.snr_db / 10) + nb * 10 ** (b.snr_db / 10))
                                   / (na + nb))),
        n_cells=na + nb, row_extent_hz=max(a.row_extent_hz, b.row_extent_hz))


class BlockDetector:
    """Spectrogram -> two-pass CFAR -> bursts, one block at a time, stitched."""

    def __init__(self, sample_rate_hz: float, fft_size: int | None = None,
                 pfa: float | None = None, params: DetectorParams | None = None):
        """Detector settings come from `params` in Hz and seconds (default: the
        profile for this sample rate) and are converted to bins here. `fft_size`
        overrides the profile's choice; `pfa` overrides its false-alarm rate."""
        self.fs = sample_rate_hz
        self.params = params or params_for_rate(sample_rate_hz)
        self.bins = self.params.in_bins(sample_rate_hz, fft_size)
        self.fft_size = self.bins.fft_size
        self.pfa = self.params.pfa if pfa is None else pfa
        self.row_dt = self.fft_size / sample_rate_hz
        self._held: list[Burst] = []

    def process(self, iq: np.ndarray, t0_s: float) -> BlockResult:
        # Remove the block's mean: real dongles have a DC offset that would sit at
        # 0 Hz as a permanent "signal". (Harmless for the simulator, mean ~ 0.)
        iq = iq - iq.mean()
        times, freqs, power_db = compute_spectrogram(iq, self.fs, self.fft_size)
        power = 10 ** (power_db / 10)
        b = self.bins
        det, noise = detect_cells(power, b.guard_bins, b.train_bins, b.train_rows, self.pfa,
                                  b.wide_factor, b.wide_guard_bins, b.wide_train_bins)
        local = segment_bursts(det, power, noise, times, freqs, self.row_dt,
                               min_cells=b.min_cells, bridge_rows=b.bridge_rows,
                               bridge_bins=b.bridge_bins)
        local = drop_dc_bursts(local, self.params.dc_exclude_hz)
        local = absorb_fragments(local, self.params.fragment_wide_hz, self.params.fragment_gap_hz)
        bursts = [replace(b, start_s=b.start_s + t0_s, end_s=b.end_s + t0_s) for b in local]
        block_end = t0_s + (times[-1] + self.row_dt / 2 if len(times) else 0.0)

        # Join held fragments from the previous block with bursts that open this one.
        out = []
        for h in self._held:
            match = next((b for b in bursts
                          if b.start_s <= t0_s + 1.5 * self.row_dt
                          and abs(b.freq_hz - h.freq_hz) < max(h.bandwidth_hz, b.bandwidth_hz) / 2),
                         None)
            if match is not None:
                bursts.remove(match)
                bursts.append(_join(h, match))
            else:
                out.append(h)
        self._held = [b for b in bursts if b.end_s >= block_end - 1.5 * self.row_dt]
        out += [b for b in bursts if b not in self._held]
        return BlockResult(times + t0_s, freqs, power, power_db,
                           sorted(out, key=lambda b: b.start_s), self.row_dt)

    def flush(self) -> list[Burst]:
        """Release bursts still held at the end of a stream."""
        held, self._held = self._held, []
        return held
