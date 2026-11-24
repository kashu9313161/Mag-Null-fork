"""Simulator-only evaluation: which contact is which true emitter, and how well
did the pipeline measure it?

This module and the tests are the only code allowed to read ground truth
(CLAUDE.md rule 10). Its output is labelled evaluation (`EvalMatch`) and must be
displayed as such, never as something the RF pipeline computed.

Burst labelling: a detected burst gets the label of the true burst that overlaps
it most in time, provided its centre lies inside that true burst's band (plus
one detection bin of slack). Bursts with no such true burst stay unlabelled
(false alarms or merged collisions).

Metrics (per contact / emitter, over all labelled bursts seen so far):
  purity        of a contact: share of its labelled bursts that carry its
                majority label. 1.0 = it never mixed emitters.
  completeness  of an emitter: share of its labelled bursts that went to the
                contact it is matched to. 1.0 = it was never split.
"""

from collections import Counter, defaultdict

import numpy as np

from magnull.tracking.profile import TrackedBurst


def label_burst(b: TrackedBurst, truth: dict[str, list], slack_hz: float = 0.0) -> str | None:
    """Truth emitter label for one detected burst, or None."""
    best, best_overlap = None, 0.0
    for label, bursts in truth.items():
        for t in bursts:
            overlap = min(b.end_s, t.end_s) - max(b.start_s, t.start_s)
            if overlap > best_overlap and abs(b.freq_hz - t.freq_hz) <= t.bandwidth_hz / 2 + slack_hz:
                best, best_overlap = label, overlap
    return best


class Evaluator:
    """Accumulates burst labels per contact as the stream runs."""

    def __init__(self, slack_hz: float = 0.0):
        self.slack_hz = slack_hz
        self.by_contact: dict[str, Counter] = defaultdict(Counter)
        self.unlabelled: Counter = Counter()

    def update(self, pairs: list[tuple[TrackedBurst, str]], truth: dict[str, list]) -> None:
        """`pairs` = (burst, contact_id) from Tracker.update; truth = true bursts
        per emitter covering the same stretch of stream time."""
        for b, cid in pairs:
            label = label_burst(b, truth, self.slack_hz)
            if label is None:
                self.unlabelled[cid] += 1
            else:
                self.by_contact[cid][label] += 1

    def apply_merges(self, merged: dict[str, str]) -> None:
        """Follow the tracker's contact merges (retired ID -> surviving ID)."""
        for gone, keep in merged.items():
            while keep in merged:                # a chain of merges
                keep = merged[keep]
            if gone in self.by_contact:
                self.by_contact[keep].update(self.by_contact.pop(gone))
            if gone in self.unlabelled:
                self.unlabelled[keep] += self.unlabelled.pop(gone)

    def emitter_totals(self) -> Counter:
        total: Counter = Counter()
        for counts in self.by_contact.values():
            total.update(counts)
        return total

    def matches(self, snapshots: list[dict], params: dict[str, dict]) -> list[dict]:
        """EvalMatch records for the given contact snapshots.

        Each contact is matched to its majority emitter. Measured values come from
        the snapshot (the pipeline's output); true values from the simulator.
        """
        totals = self.emitter_totals()
        out = []
        for s in snapshots:
            counts = self.by_contact.get(s["id"], Counter())
            n = sum(counts.values())
            label, hits = counts.most_common(1)[0] if counts else (None, 0)
            truth = params.get(label, {}) if label else {}
            prof = s["hop_profile"]
            meas_hop = prof.get("hop_interval_s")
            true_hop = truth.get("hop_interval_s")
            channels = truth.get("channels_hz")
            out.append(dict(
                contact_id=s["id"], truth_emitter_id=label, truth_kind=truth.get("kind"),
                n_labelled=n, n_unlabelled=self.unlabelled.get(s["id"], 0),
                purity=hits / n if n else None,
                completeness=hits / totals[label] if label and totals[label] else None,
                measured_hop_interval_s=meas_hop, true_hop_interval_s=true_hop,
                hop_interval_error=(abs(meas_hop - true_hop) / true_hop
                                    if meas_hop and true_hop else None),
                measured_bandwidth_hz=s["rf"]["median_bandwidth_hz"],
                true_bandwidth_hz=truth.get("occupied_bandwidth_hz"),
                measured_centre_hz=s["rf"]["centre_hz"],
                true_centre_hz=float(np.mean(channels)) if channels else None,
            ))
        return out


def association_scores(ev: Evaluator, contact_ids: list[str]) -> dict:
    """Overall purity and completeness over the given (e.g. confirmed) contacts.

    purity       = sum over contacts of majority-label count / all labelled bursts
                   in those contacts
    completeness = mean over emitters of (bursts in the emitter's best contact /
                   all of that emitter's labelled bursts, in any contact)
    """
    totals = ev.emitter_totals()
    labelled = sum(sum(ev.by_contact[c].values()) for c in contact_ids)
    majority = sum(ev.by_contact[c].most_common(1)[0][1]
                   for c in contact_ids if ev.by_contact[c])
    per_emitter = {}
    for label, total in totals.items():
        best = max((ev.by_contact[c][label] for c in contact_ids), default=0)
        per_emitter[label] = best / total
    return dict(purity=majority / labelled if labelled else None,
                completeness=float(np.mean(list(per_emitter.values()))) if per_emitter else None,
                completeness_per_emitter=per_emitter)


def truth_tracks(source, t_s: float, lat: float, lon: float, alt_m: float) -> list[dict] | None:
    """Simulator truth positions for display, labelled as such (None for real RF)."""
    if not hasattr(source, "truth_tracks"):
        return None
    return [dict(emitter_id=t["emitter_id"],
                 position=dict(lat=t["position"][0], lon=t["position"][1],
                               alt_m=t["position"][2], provenance="simulated_truth",
                               uncertainty=None))
            for t in source.truth_tracks(t_s, lat, lon, alt_m)]
