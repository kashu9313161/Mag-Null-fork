"""Operations: risk, rules, allowlist, workflow, storage and evidence in one place.

The live pipeline calls `on_block` with every IQ block and `on_frame` with every
frame's contact snapshots, alerts and bursts. The API calls `act`, the allowlist
methods and the history/export reads. One instance lives for the whole app, so
workflow state and the allowlist survive source switches (contact IDs are never
reused, so a workflow is keyed by contact ID safely).
"""

import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from magnull.ops.evidence import EvidenceRecorder
from magnull.ops.risk import risk_score
from magnull.ops.rules import Fingerprint, RuleState, apply_rules
from magnull.ops.store import Store
from magnull.ops.workflow import ContactWorkflow

SNAPSHOT_EVERY_S = 1.0          # history resolution, stream seconds per contact
EVIDENCE_ALERTS = ("new_confirmed", "swarm", "rf_silence_after_rise", "hop_profile_change")


class Operations:
    def __init__(self, data_dir: Path, evidence_half_window_s: float = 0.02):
        self.store = Store(Path(data_dir) / "magnull.db")
        self.evidence = EvidenceRecorder(Path(data_dir) / "evidence", evidence_half_window_s)
        self.rules = RuleState()
        self.workflows: dict[str, ContactWorkflow] = {}
        self.allow = [self._fp(e) for e in self.store.allowlist()]
        self.session = 0
        self.lock = threading.Lock()
        self._snap_due: dict[str, float] = {}
        self._latest: dict[str, dict] = {}

    @staticmethod
    def _fp(entry: dict) -> Fingerprint:
        keys = Fingerprint.__dataclass_fields__
        return Fingerprint(**{k: v for k, v in entry.items() if k in keys})

    def close(self) -> None:
        self.store.close()

    # ---------------------------------------------------------------- pipeline side
    def start_session(self, source: str, description: str, fs: float, centre: float) -> int:
        with self.lock:
            self.session = self.store.new_session(source, description, fs, centre)
            self.rules = RuleState()
            self._snap_due.clear()
            self.evidence.reset(fs, centre)
            return self.session

    def on_block(self, t0_s: float, iq: np.ndarray) -> None:
        for rec in self.evidence.push(t0_s, iq, self.session):
            self.store.record_evidence(rec)

    def allowlisted_ids(self, snaps: list[dict]) -> dict[str, str]:
        return {s["id"]: fp.label for s in snaps for fp in self.allow if fp.matches(s)}

    def on_frame(self, t_s: float, snaps: list[dict], alerts: list[dict],
                 bursts: list[dict]) -> tuple[list[dict], list[dict]]:
        """Enrich snapshots (risk, operator), add rule alerts, suppress allowlisted
        contacts' alerts, persist, queue evidence. Returns (snapshots, visible alerts)."""
        with self.lock:
            allowed = self.allowlisted_ids(snaps)
            alerts = list(alerts) + apply_rules(self.rules, snaps, t_s, set(allowed))
            for a in alerts:
                a["suppressed"] = a["contact_id"] in allowed and a["type"] != "swarm"
            out = []
            for s in snaps:
                s = dict(s)
                wf = self.workflows.setdefault(s["id"], ContactWorkflow(s["id"]))
                s["risk"] = risk_score(s, in_swarm=s["id"] in self.rules.swarm_members,
                                       allowlisted=s["id"] in allowed)
                s["operator"] = dict(wf.summary(), allowlisted=s["id"] in allowed,
                                     allowlist_label=allowed.get(s["id"]))
                s["unavailable"] = {k: v for k, v in s["unavailable"].items()
                                    if k not in ("risk", "operator")}
                out.append(s)
                self._latest[s["id"]] = s
            due = [s["id"] for s in out if t_s - self._snap_due.get(s["id"], -1e9) >= SNAPSHOT_EVERY_S]
            for cid in due:
                self._snap_due[cid] = t_s
            session = self.session
        self.store.record_frame(session, t_s, out, bursts, alerts, due)
        for a in alerts:
            if not a["suppressed"] and a["severity"] == "warning" and a["type"] in EVIDENCE_ALERTS:
                self.evidence.request(a["t_s"], a["contact_id"], a["type"], a["reason"])
        visible = [{k: v for k, v in a.items() if k != "suppressed"} for a in alerts
                   if not a["suppressed"]]
        return out, visible

    # ---------------------------------------------------------------- API side
    def latest(self, contact_id: str) -> dict | None:
        """Full enriched snapshot (risk terms, workflow history) of one contact."""
        with self.lock:
            return self._latest.get(contact_id)

    def act(self, contact_id: str, action: str, note: str = "", classification: str | None = None,
            disposition: str | None = None) -> dict:
        with self.lock:
            wf = self.workflows.setdefault(contact_id, ContactWorkflow(contact_id))
            rec = wf.apply(action, time.time(), note, classification, disposition)
            summary = wf.summary()
        self.store.record_action(rec)
        return dict(record=rec, workflow=summary)

    def allowlist_contact(self, contact_id: str, label: str) -> dict:
        with self.lock:
            snap = self._latest.get(contact_id)
        if snap is None:
            raise KeyError(contact_id)
        fp = Fingerprint.from_snapshot(snap, label or f"allowlisted {contact_id}")
        entry = {k: v for k, v in asdict(fp).items() if k not in ("id", "label")}
        fp.id = self.store.add_allowlist(fp.label, entry)
        with self.lock:
            self.allow.append(fp)
        self.store.record_action(dict(wall_time=time.time(), contact_id=contact_id,
                                      action="allowlist", from_state=None, to_state=None,
                                      note=f"fingerprint {fp.label}: centre {fp.centre_hz / 1e6:.3f} MHz "
                                           f"+/- {fp.band_tol_hz / 1e6:.2f}, bandwidth "
                                           f"{fp.bandwidth_hz / 1e3:.0f} kHz, hop "
                                           f"{'-' if fp.hop_interval_s is None else f'{fp.hop_interval_s * 1e3:.2f} ms'}",
                                      classification=None, disposition=None))
        return asdict(fp)

    def remove_allowlist(self, entry_id: int) -> None:
        self.store.remove_allowlist(entry_id)
        with self.lock:
            self.allow = [f for f in self.allow if f.id != entry_id]
