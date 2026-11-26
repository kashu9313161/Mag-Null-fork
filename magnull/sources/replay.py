"""Replay recorded IQ from a file, as if it were coming off a receiver.

Raw formats (headerless: the caller supplies sample rate and centre frequency):

  .cu8    interleaved unsigned 8-bit I, Q  -- what `rtl_sdr` and
          `scripts/record_iq.py` write (RTL-SDR native format)
  .ci16   interleaved signed 16-bit little-endian I, Q (SigMF "ci16_le"),
          e.g. the Tampere drone recordings
  .cfile  interleaved float32 I, Q (= numpy complex64) -- GNU Radio's file sink

or a SigMF pair (`from_sigmf`), whose .sigmf-meta file supplies the datatype,
sample rate and centre frequency.

Streaming: every `read` seeks to the current position and reads exactly the
bytes for that block, then converts them to complex64. Only one block is ever in
memory, so a recording far larger than RAM replays fine. At the end of the file
playback wraps to the start (`loop=True`) or raises.
"""

from pathlib import Path

import numpy as np

from magnull.sources.base import SignalSource, SourceError, SourceUnavailable, cu8_to_complex64

FORMATS = {".cu8": "cu8", ".ci16": "ci16", ".cfile": "cf32", ".c64": "cf32", ".cf32": "cf32"}
SIGMF_TYPES = {"cu8": "cu8", "ci16_le": "ci16", "cf32_le": "cf32"}
BYTES_PER_SAMPLE = {"cu8": 2, "ci16": 4, "cf32": 8}


def ci16_to_complex64(raw: np.ndarray) -> np.ndarray:
    """Interleaved int16 I/Q -> complex64, scaled so full scale (+/-32768) is +/-1.

    The scale does not matter to CFAR (it is relative), but a fixed, documented
    scale keeps power readings comparable between blocks.
    """
    x = raw.astype(np.float32) / 32768.0
    return (x[0::2] + 1j * x[1::2]).astype(np.complex64)


class FileReplaySource(SignalSource):
    kind = "replay"
    realtime = False

    def __init__(self, path: str | Path, sample_rate_hz: float, centre_freq_hz: float = 0.0,
                 fmt: str | None = None, loop: bool = True, label: str | None = None):
        self.path = Path(path)
        if not self.path.is_file():
            raise SourceUnavailable(f"replay file not found: {self.path}")
        self.fmt = fmt or FORMATS.get(self.path.suffix.lower())
        if self.fmt not in BYTES_PER_SAMPLE:
            raise SourceUnavailable(
                f"unknown IQ format for {self.path.name}; use .cu8, .ci16 or .cfile, or pass fmt")
        self._bps = BYTES_PER_SAMPLE[self.fmt]
        self.n_samples = self.path.stat().st_size // self._bps
        if self.n_samples == 0:
            raise SourceUnavailable(f"replay file is empty: {self.path}")
        self._file = open(self.path, "rb")
        self.sample_rate_hz = float(sample_rate_hz)
        self.centre_freq_hz = float(centre_freq_hz)
        self.loop = loop
        self.label = label                                     # e.g. a dataset title
        self._pos = 0                                          # next sample index

    @classmethod
    def from_sigmf(cls, meta_path: str | Path, loop: bool = True,
                   label: str | None = None) -> "FileReplaySource":
        """Open a SigMF recording: <name>.sigmf-meta next to <name>.sigmf-data."""
        from magnull.sources.recordings import read_sigmf_meta      # noqa: PLC0415
        meta_path = Path(meta_path)
        if not meta_path.is_file():
            raise SourceUnavailable(f"SigMF metadata not found: {meta_path}")
        meta = read_sigmf_meta(meta_path)
        fmt = SIGMF_TYPES.get(meta["datatype"])
        if fmt is None:
            raise SourceUnavailable(f"unsupported SigMF datatype {meta['datatype']!r}")
        data = meta_path.with_suffix(".sigmf-data")
        src = cls(data, meta["sample_rate_hz"], meta["centre_freq_hz"], fmt=fmt, loop=loop,
                  label=label)
        src.citation = meta["citation"]
        return src

    def _take(self, start: int, count: int) -> np.ndarray:
        self._file.seek(start * self._bps)
        if self.fmt == "cu8":
            return cu8_to_complex64(np.fromfile(self._file, np.uint8, 2 * count))
        if self.fmt == "ci16":
            return ci16_to_complex64(np.fromfile(self._file, "<i2", 2 * count))
        return np.fromfile(self._file, "<c8", count).astype(np.complex64)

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
        return out[0] if len(out) == 1 else np.concatenate(out)

    def close(self) -> None:
        if self.n_samples:
            self._file.close()
        self.n_samples = 0

    def describe(self) -> str:
        name = self.label or self.path.name
        return (f"replay {name} ({self.fmt}, {self.sample_rate_hz / 1e6:g} MS/s, "
                f"{self.n_samples / self.sample_rate_hz:.1f} s, loop={self.loop})")


def write_cu8(path: str | Path, iq: np.ndarray) -> None:
    """Quantise complex IQ in about [-1, 1] to .cu8 (the inverse of cu8_to_complex64).

    Used by tests and to save simulated scenes in the RTL-SDR format.
    """
    inter = np.empty(2 * len(iq), dtype=np.float32)
    inter[0::2], inter[1::2] = iq.real, iq.imag
    np.clip(np.round(inter * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(path)


def write_ci16(path: str | Path, iq: np.ndarray) -> None:
    """Quantise complex IQ in about [-1, 1] to interleaved int16 (inverse of ci16_to_complex64)."""
    inter = np.empty(2 * len(iq), dtype=np.float32)
    inter[0::2], inter[1::2] = iq.real, iq.imag
    np.clip(np.round(inter * 32768.0), -32768, 32767).astype("<i2").tofile(path)
