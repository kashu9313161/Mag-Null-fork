"""Transparent risk score: a weighted sum of named terms, every term shown.

Each term is a number in [0, 1] computed from the contact's own measurements,
multiplied by a weight; the weights sum to 1 and the score is reported 0-100.
The weights are ILLUSTRATIVE engineering choices, not calibrated against any
incident data, and the score is NOT a classification: it says "how much does
this contact look like something an operator should look at", nothing more.
An allowlisted contact scores 0 with the reason shown.
"""

from dataclasses import dataclass

import numpy as np

# ILLUSTRATIVE weights (sum to 1). Changing one changes only that term's share.
WEIGHTS = {
    "drone_like_waveform": 0.30,
    "hop_regularity": 0.15,
    "persistence": 0.15,
    "rising_power": 0.15,
    "signal_strength": 0.10,
    "swarm_context": 0.15,
}
PERSISTENCE_FULL_S = 10.0      # heard this long (stream s) -> persistence term 1
SNR_FULL_DB = 30.0             # median SNR this high -> strength term 1
RISE_FULL_DB_PER_S = 20.0      # power slope this steep -> rising term 1


@dataclass(frozen=True)
class Term:
    name: str
    value: float          # 0..1
    weight: float
    reason: str

    @property
    def contribution(self) -> float:
        return 100 * self.value * self.weight


def power_slope_db_per_s(power_series: list) -> float | None:
    """Least-squares slope of peak power vs time over the recent series, dB/s."""
    if len(power_series) < 6:
        return None
    t, p = np.array(power_series, dtype=float).T
    if np.ptp(t) <= 0:
        return None
    return float(np.polyfit(t - t[0], p, 1)[0])


def risk_score(snap: dict, in_swarm: bool = False, allowlisted: bool = False) -> dict:
    """Risk for one contact snapshot -> {"score", "terms": [...], "note"}."""
    hp, rf = snap["hop_profile"], snap["rf"]
    wtype = snap["waveform_type"]
    heard = max(0.0, snap["last_heard_s"] - snap["first_heard_s"])
    slope = power_slope_db_per_s(rf.get("power_series") or [])
    terms = [
        Term("drone_like_waveform", 1.0 if wtype in ("narrowband_hopper", "wideband_ofdm") else 0.0,
             WEIGHTS["drone_like_waveform"],
             f"measured waveform '{wtype}' (hopper or wideband OFDM = drone-link-like)"),
        Term("hop_regularity", 0.0 if hp["insufficient_evidence"] or hp["stability"] is None
             else float(np.clip(hp["stability"], 0, 1)), WEIGHTS["hop_regularity"],
             "insufficient evidence" if hp["insufficient_evidence"]
             else f"hop-profile stability {hp['stability']:.2f}"),
        Term("persistence", float(min(1.0, heard / PERSISTENCE_FULL_S)), WEIGHTS["persistence"],
             f"heard for {heard:.1f} s (full at {PERSISTENCE_FULL_S:g} s)"),
        Term("rising_power", 0.0 if slope is None else float(np.clip(slope / RISE_FULL_DB_PER_S, 0, 1)),
             WEIGHTS["rising_power"],
             "too few bursts" if slope is None else f"peak power trend {slope:+.1f} dB/s"),
        Term("signal_strength", float(np.clip(rf["snr_median_db"] / SNR_FULL_DB, 0, 1)),
             WEIGHTS["signal_strength"], f"median SNR {rf['snr_median_db']:.1f} dB"),
        Term("swarm_context", 1.0 if in_swarm else 0.0, WEIGHTS["swarm_context"],
             "part of a current swarm group" if in_swarm else "not in a swarm group"),
    ]
    score = 0.0 if allowlisted else sum(t.contribution for t in terms)
    return dict(
        score=round(score, 1),
        terms=[dict(name=t.name, value=round(t.value, 3), weight=t.weight,
                    contribution=round(t.contribution, 1), reason=t.reason) for t in terms],
        note=("allowlisted: score forced to 0" if allowlisted else
              "weighted sum of the terms below; weights are illustrative, not calibrated; "
              "not a classification"),
    )
