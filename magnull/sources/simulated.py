"""SignalSource adapter for the simulator, streaming in continuous stream time.

`read` returns IQ only, so the pipeline downstream cannot see labels even by
accident (CLAUDE.md rule 1). The scene is generated block by block with a fixed
pattern seed and a running stream clock, so hop patterns continue across block
edges; only the noise changes seed per block.

The source *keeps* the ground truth of what it generated (truth bursts per
emitter, emitter parameters, truth trajectories) in a bounded log. Those
`truth_*` methods exist for `magnull.eval` and tests only (CLAUDE.md rule 10); a
test checks that nothing else in `magnull` calls them.
"""

from collections import deque

import numpy as np

from magnull.sources.base import SignalSource
from magnull.sources.demo import DemoScene, demo_scene
from magnull.sources.simulator import TruthBurst, scene

TRUTH_LOG_S = 60.0       # how much truth history is kept (stream seconds)


class SimulatorSource(SignalSource):
    kind = "simulator"
    realtime = False
    scene: str | None = None                 # console drone-count preset, if one was used

    def __init__(self, sample_rate_hz: float = 20e6, emitters: list | None = None,
                 seed: int = 0, demo: DemoScene | None = None):
        if emitters is None:
            demo = demo or demo_scene(seed=seed, sample_rate_hz=sample_rate_hz)
            emitters = demo.emitters
        self.sample_rate_hz = sample_rate_hz
        self.centre_freq_hz = 0.0            # simulated spectrum is offsets only
        self.emitters = emitters
        self._trajectories = demo.trajectories if demo else {}
        self._pattern_seed = demo.pattern_seed if demo else seed
        self._seed = seed
        self._reads = 0
        self._t = 0.0                        # stream time of the next sample
        self._truth: dict[str, deque[TruthBurst]] = {e.label: deque() for e in emitters}
        self._params: dict[str, dict] = {}

    def read(self, n_samples: int) -> np.ndarray:
        iq, truths = scene(self.sample_rate_hz, n_samples / self.sample_rate_hz, self.emitters,
                           seed=self._seed * 100_003 + self._reads, t0_s=self._t,
                           pattern_seed=self._pattern_seed)
        self._reads += 1
        self._t += n_samples / self.sample_rate_hz
        for tr in truths:                    # logged for magnull.eval; never returned here
            log = self._truth[tr.label]
            for b in tr.bursts:
                if not log or b.start_s > log[-1].start_s:   # a burst spans two blocks once
                    log.append(b)
            while log and log[0].end_s < self._t - TRUTH_LOG_S:
                log.popleft()
            self._params[tr.label] = dict(tr.params, kind=tr.kind)
        return iq[:n_samples]

    def describe(self) -> str:
        n_hop = sum(1 for e in self.emitters if hasattr(e, "channels_hz"))
        others = len(self.emitters) - n_hop
        extra = f" + {others} interferer" + ("s" if others > 1 else "") if others else ""
        return f"simulator, {n_hop} illustrative drone{'s' if n_hop != 1 else ''}{extra}"

    # ---- ground truth: for magnull.eval and tests ONLY -------------------------
    def truth_bursts(self, t_from: float, t_to: float) -> dict[str, list[TruthBurst]]:
        """True bursts overlapping [t_from, t_to), per emitter label."""
        return {k: [b for b in log if b.end_s > t_from and b.start_s < t_to]
                for k, log in self._truth.items()}

    def truth_params(self) -> dict[str, dict]:
        """True emitter parameters (hop interval, bandwidth, ...) per label."""
        return dict(self._params)

    def truth_tracks(self, t_s: float, lat: float, lon: float, alt_m: float) -> list[dict]:
        """True map positions of every emitter that has a trajectory."""
        return [dict(emitter_id=label, position=traj.position(t_s, lat, lon, alt_m))
                for label, traj in self._trajectories.items()]
