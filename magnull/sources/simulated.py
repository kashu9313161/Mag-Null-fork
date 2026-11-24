"""SignalSource adapter for the simulator.

Each `read` simulates a fresh stretch of the scene with the next seed. The
simulator's ground truth is thrown away here: a source returns IQ only, so the
pipeline downstream cannot see labels even by accident (CLAUDE.md rule 1).
Tests that need truth call `simulator.scene` directly.

Blocks are statistically continuous (same emitters, same noise level) but not
phase-continuous across a block edge: a hop can be cut at the boundary. That is
fine for a display stream and is the same behaviour P4 had.
"""

import numpy as np

from magnull.sources.base import SignalSource
from magnull.sources.simulator import FHSSConfig, OvenConfig, scene


def default_emitters() -> list:
    """Two ILLUSTRATIVE hoppers on separate halves of the band + an illustrative oven."""
    channels = np.linspace(-8e6, 8e6, 16)
    return [
        FHSSConfig(channels_hz=tuple(channels[channels < 0]), snr_db=15, label="A"),
        FHSSConfig(channels_hz=tuple(channels[channels > 0]), hop_interval_s=3e-3,
                   duty=0.6, snr_db=10, label="B"),
        OvenConfig(),
    ]


class SimulatorSource(SignalSource):
    kind = "simulator"
    realtime = False

    def __init__(self, sample_rate_hz: float = 20e6, emitters: list | None = None,
                 seed: int = 0):
        self.sample_rate_hz = sample_rate_hz
        self.centre_freq_hz = 0.0            # simulated spectrum is offsets only
        self.emitters = emitters if emitters is not None else default_emitters()
        self._seed = seed
        self._reads = 0

    def read(self, n_samples: int) -> np.ndarray:
        iq, _truth = scene(self.sample_rate_hz, n_samples / self.sample_rate_hz,
                           self.emitters, seed=self._seed + self._reads)   # truth discarded
        self._reads += 1
        return iq[:n_samples]

    def describe(self) -> str:
        return f"simulator, {len(self.emitters)} illustrative emitters"
