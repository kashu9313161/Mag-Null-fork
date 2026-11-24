"""Offline run of the live pipeline on a simulated scene, with evaluation.

Same code path as the API (BlockDetector -> Tracker), just without the
WebSocket. Used by tests and scripts/plot_contacts.py. Truth is read here
because this is the evaluation package.
"""

from dataclasses import dataclass, field

from magnull.dsp.blocks import BlockDetector
from magnull.eval.match import Evaluator
from magnull.sources.simulated import SimulatorSource
from magnull.tracking.contacts import Tracker, TrackerParams
from magnull.tracking.profile import TrackedBurst


@dataclass
class RunResult:
    tracker: Tracker
    evaluator: Evaluator
    pairs: list = field(default_factory=list)          # (TrackedBurst, contact_id), all
    alerts: list = field(default_factory=list)
    blocks: list = field(default_factory=list)          # BlockResult, if kept
    duration_s: float = 0.0


def run_scene(source: SimulatorSource, seconds: float, block_s: float = 0.05,
              params: TrackerParams | None = None, keep_blocks: bool = False,
              tracker_step_s: float = 0.0025) -> RunResult:
    """Stream `seconds` of the source through detection, tracking and evaluation.

    Like the API, the tracker is stepped in small slices of each block
    (`tracker_step_s`, 2.5 ms = one 100 ms display frame of the simulator).
    """
    det = BlockDetector(source.sample_rate_hz)
    tracker = Tracker(params)
    ev = Evaluator(slack_hz=source.sample_rate_hz / 1024)
    res = RunResult(tracker, ev)
    n = int(round(block_s * source.sample_rate_hz))
    t = 0.0
    while t < seconds - 1e-9:
        block = det.process(source.read(n), t)
        if keep_blocks:
            res.blocks.append(block)
        steps = max(1, int(round(block_s / tracker_step_s)))
        for k in range(steps):
            lo, hi = t + k * block_s / steps, t + (k + 1) * block_s / steps
            batch = [TrackedBurst.from_burst(b) for b in block.bursts if lo <= b.start_s < hi
                     or (k == 0 and b.start_s < lo)]
            pairs, alerts = tracker.update(batch, now_s=hi)
            res.pairs += pairs
            res.alerts += alerts
            truth = source.truth_bursts(hi - 2 * block_s, hi + block_s)
            ev.update(pairs, truth)
            ev.apply_merges(tracker.merged)
        t += block_s
    res.duration_s = t
    return res
