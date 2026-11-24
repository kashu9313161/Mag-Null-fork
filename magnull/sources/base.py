"""Common interface for anything that produces IQ samples.

The pipeline (spectrogram -> CA-CFAR -> bursts) only needs three things from a
source: a block of complex64 samples, the sample rate, and the frequency the
receiver is tuned to. Hiding the simulator, a recorded file and a real RTL-SDR
behind one interface means the detection code cannot tell them apart, and the
real-hardware path can be tested without hardware (use a replay file).

Sources return IQ only. A simulator adapter discards ground truth here, so no
label can leak into the pipeline through a source (CLAUDE.md rule 1).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class SourceError(RuntimeError):
    """A source failed while running (e.g. the dongle was unplugged)."""


class SourceUnavailable(SourceError):
    """A source could not be opened. The message says what to do about it."""


@dataclass(frozen=True)
class TuningLimits:
    """What a receiver can be tuned to. `None` means not tunable."""
    min_freq_hz: float
    max_freq_hz: float
    gains_db: tuple[float, ...] = ()      # valid manual gains; empty = no gain control
    note: str = ""


class SignalSource(ABC):
    """A receive-only IQ source.

    Attributes every source sets:
      kind            short identifier: "simulator", "replay", "rtlsdr"
      sample_rate_hz  complex samples per second
      centre_freq_hz  RF frequency of the 0 Hz offset (0.0 when it has no meaning,
                      as for the simulator, whose spectrum is offsets only)
      realtime        True if `read` is paced by hardware (wall clock), False if
                      it returns as fast as it can compute or load samples
    """

    kind: str = "base"
    sample_rate_hz: float
    centre_freq_hz: float = 0.0
    realtime: bool = False

    @abstractmethod
    def read(self, n_samples: int) -> np.ndarray:
        """Return the next `n_samples` complex64 samples."""

    def close(self) -> None:
        """Release the device or file. Safe to call twice."""

    # Receiving controls. Only tunable sources override these.
    @property
    def limits(self) -> TuningLimits | None:
        return None

    @property
    def gain_db(self) -> float | None:
        """Manual gain in dB, or None for automatic gain (or no gain control)."""
        return None

    def tune(self, centre_freq_hz: float) -> None:
        raise SourceError(f"{self.kind} source is not tunable")

    def set_gain(self, gain_db: float | None) -> None:
        raise SourceError(f"{self.kind} source has no gain control")

    def describe(self) -> str:
        """One line for the status panel."""
        return self.kind


def cu8_to_complex64(raw: np.ndarray) -> np.ndarray:
    """Interleaved unsigned 8-bit I/Q (RTL-SDR native, `rtl_sdr` .cu8 files) -> complex64.

    The ADC codes 0..255 are centred on 127.5, so (x - 127.5) / 127.5 maps them to
    roughly [-1, 1]. The scale does not matter to CFAR (it is relative); the
    offset does, or a large DC spike appears at 0 Hz.
    """
    x = (np.asarray(raw, dtype=np.float32) - 127.5) / 127.5
    return (x[0::2] + 1j * x[1::2]).astype(np.complex64)
