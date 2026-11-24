"""Replay recorded IQ from a file, as if it were coming off a receiver.

Two raw formats, both headerless, so the sample rate and centre frequency must
be supplied by the caller (they are not stored in the file):

  .cu8    interleaved unsigned 8-bit I, Q  -- what `rtl_sdr` and
          `scripts/record_iq.py` write (RTL-SDR native format)
  .cfile  interleaved float32 I, Q (= numpy complex64) -- GNU Radio's file sink

The file is memory-mapped, so a multi-gigabyte recording is not loaded into RAM.
At the end of the file playback wraps to the start (`loop=True`) or raises.
"""

from pathlib import Path

import numpy as np

from magnull.sources.base import SignalSource, SourceError, SourceUnavailable, cu8_to_complex64

FORMATS = {".cu8": "cu8", ".cfile": "cf32", ".c64": "cf32", ".cf32": "cf32"}


class FileReplaySource(SignalSource):
    kind = "replay"
    realtime = False

    def __init__(self, path: str | Path, sample_rate_hz: float, centre_freq_hz: float = 0.0,
                 fmt: str | None = None, loop: bool = True):
        self.path = Path(path)
        if not self.path.is_file():
            raise SourceUnavailable(f"replay file not found: {self.path}")
        self.fmt = fmt or FORMATS.get(self.path.suffix.lower())
        if self.fmt not in ("cu8", "cf32"):
            raise SourceUnavailable(
                f"unknown IQ format for {self.path.name}; use .cu8 or .cfile, or pass fmt")
        dtype = np.uint8 if self.fmt == "cu8" else np.complex64
        self._data = np.memmap(self.path, dtype=dtype, mode="r")
        self._per_sample = 2 if self.fmt == "cu8" else 1      # array items per IQ sample
        self.n_samples = len(self._data) // self._per_sample
        if self.n_samples == 0:
            raise SourceUnavailable(f"replay file is empty: {self.path}")
        self.sample_rate_hz = float(sample_rate_hz)
        self.centre_freq_hz = float(centre_freq_hz)
        self.loop = loop
        self._pos = 0                                          # next sample index

    def _take(self, start: int, count: int) -> np.ndarray:
        raw = self._data[start * self._per_sample:(start + count) * self._per_sample]
        return cu8_to_complex64(raw) if self.fmt == "cu8" else np.array(raw, dtype=np.complex64)

    def read(self, n_samples: int) -> np.ndarray:
        if self.n_samples == 0:
            raise SourceError("replay source is closed")
        out = []
        need = n_samples
        while need:
            if self._pos >= self.n_samples:
                if not self.loop:
                    raise SourceError(f"end of replay file {self.path.name}")
                self._pos = 0
            count = min(need, self.n_samples - self._pos)
            out.append(self._take(self._pos, count))
            self._pos += count
            need -= count
        return np.concatenate(out)

    def close(self) -> None:
        # np.memmap closes the file when the last reference goes; drop ours.
        self._data = np.empty(0, dtype=np.uint8)
        self.n_samples = 0

    def describe(self) -> str:
        return (f"replay {self.path.name} ({self.fmt}, "
                f"{self.n_samples / self.sample_rate_hz:.1f} s, loop={self.loop})")


def write_cu8(path: str | Path, iq: np.ndarray) -> None:
    """Quantise complex IQ in about [-1, 1] to .cu8 (the inverse of cu8_to_complex64).

    Used by tests and to save simulated scenes in the RTL-SDR format.
    """
    inter = np.empty(2 * len(iq), dtype=np.float32)
    inter[0::2], inter[1::2] = iq.real, iq.imag
    np.clip(np.round(inter * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(path)
