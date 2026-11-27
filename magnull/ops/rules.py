"""Extra alert rules (P7) and the RF-fingerprint allowlist.

* Swarm: several drone-link-like contacts (hoppers / wideband OFDM) confirmed at
  the same time raise ONE grouped alert, re-raised only when the group grows.
* RF silence after rising power: a contact whose peak power was rising then goes
  quiet. A HEURISTIC carried over from v1's "terminal guidance" idea (a link that
  strengthens and then stops); it is not evidence of intent.
* Allowlist: entries match by RF fingerprint (band, hop interval, bandwidth),
  never by serial or identity. Alerts for matching contacts are suppressed.

Thresholds are ILLUSTRATIVE.
"""

from dataclasses import dataclass, field

from magnull.ops.risk import power_slope_db_per_s

SWARM_MIN_CONTACTS = 3                    # illustrative
DRONE_LIKE = ("narrowband_hopper", "wideband_ofdm")
RISE_MIN_DB_PER_S = 3.0                   # illustrative "rising" threshold


@dataclass
class Fingerprint:
    """An allowlist entry. A contact matches if every given field is within tolerance."""
    id: int | None
    label: str
    centre_hz: float
    band_tol_hz: float
    bandwidth_hz: float
    bandwidth_tol: float = 0.2            # relative
    hop_interval_s: float | None = None
    hop_tol: float = 0.1                  # relative

    def matches(self, snap: dict) -> bool:
        rf, hp = snap["rf"], snap["hop_profile"]
        if abs(rf["centre_hz"] - self.centre_hz) > self.band_tol_hz:
            return False
        if abs(rf["median_bandwidth_hz"] / max(self.bandwidth_hz, 1.0) - 1) > self.bandwidth_tol:
            return False
        if self.hop_interval_s is not None:
            hop = hp.get("hop_interval_s")
            if hop is None or abs(hop / self.hop_interval_s - 1) > self.hop_tol:
                return False
        return True

    @classmethod
    def from_snapshot(cls, snap: dict, label: str) -> "Fingerprint":
        """Allowlist entry from a contact's current measurements."""
        rf, hp = snap["rf"], snap["hop_profile"]
        return cls(id=None, label=label, centre_hz=rf["centre_hz"],
                   band_tol_hz=max(rf["span_hz"] / 2 + rf["median_bandwidth_hz"], 1e6),
                   bandwidth_hz=rf["median_bandwidth_hz"],
                   hop_interval_s=None if hp["insufficient_evidence"] else hp["hop_interval_s"])


@dataclass
class RuleState:
    swarm_members: frozenset = frozenset()
    rising: dict = field(default_factory=dict)      # contact id -> last slope seen while active
    silenced: set = field(default_factory=set)       # contacts already alerted for silence


def swarm_group(snaps: list[dict], allowlisted: set[str]) -> frozenset:
    return frozenset(s["id"] for s in snaps
                     if s["state"] == "CONFIRMED" and s["waveform_type"] in DRONE_LIKE
                     and s["id"] not in allowlisted)


def apply_rules(state: RuleState, snaps: list[dict], now_s: float,
                allowlisted: set[str]) -> list[dict]:
    """New alerts (as dicts) from the swarm and RF-silence rules for this frame."""
    alerts = []
    group = swarm_group(snaps, allowlisted)
    if len(group) >= SWARM_MIN_CONTACTS and not group <= state.swarm_members:
        members = ", ".join(sorted(group))
        alerts.append(dict(t_s=now_s, contact_id=sorted(group)[0], type="swarm", severity="warning",
                           reason=f"{len(group)} drone-link-like contacts confirmed at once: {members} "
                                  f"(threshold {SWARM_MIN_CONTACTS}, illustrative)",
                           members=sorted(group)))
    state.swarm_members = group if len(group) >= SWARM_MIN_CONTACTS else frozenset()

    for s in snaps:
        cid = s["id"]
        if s["state"] == "CONFIRMED":
            slope = power_slope_db_per_s(s["rf"].get("power_series") or [])
            if slope is not None:
                state.rising[cid] = slope
            state.silenced.discard(cid)
        elif s["state"] == "QUIET" and cid not in state.silenced and cid not in allowlisted:
            slope = state.rising.get(cid)
            if slope is not None and slope >= RISE_MIN_DB_PER_S:
                state.silenced.add(cid)
                alerts.append(dict(t_s=now_s, contact_id=cid, type="rf_silence_after_rise",
                                   severity="warning",
                                   reason=f"HEURISTIC: peak power was rising ({slope:+.1f} dB/s) "
                                          "then the contact went quiet. Not evidence of intent."))
    return alerts
