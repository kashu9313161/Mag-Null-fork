"""Evaluation alongside the live stream (simulator source only).

The API hands this object the contact assignments it made; this object fetches
the matching ground truth from the simulator source and turns it into labelled
evaluation output (EvalMatch records and truth tracks). Keeping the truth
access here means `magnull.api` never reads ground truth itself (CLAUDE.md rule 10).
"""

from magnull.eval.match import Evaluator, truth_tracks


class LiveEvaluation:
    def __init__(self, source):
        self.source = source
        self.evaluator = Evaluator(slack_hz=source.sample_rate_hz / 1024)

    def update(self, pairs: list, t_from: float, t_to: float,
               merged: dict[str, str] | None = None) -> None:
        """Label this frame's (burst, contact_id) assignments against truth."""
        if pairs:
            self.evaluator.update(pairs, self.source.truth_bursts(t_from, t_to))
        if merged:
            self.evaluator.apply_merges(merged)

    def matches(self, snapshots: list[dict]) -> list[dict]:
        return self.evaluator.matches(snapshots, self.source.truth_params())

    def tracks(self, t_s: float, lat: float, lon: float, alt_m: float) -> list[dict] | None:
        return truth_tracks(self.source, t_s, lat, lon, alt_m)
