"""Operator workflow per contact: NEW -> ACKNOWLEDGED -> CLASSIFIED -> DISPOSITION -> CLOSED.

Classification is the operator's judgement (friendly / unknown / suspicious),
never the pipeline's. Disposition uses the three response tiers in CISA's UAS
guidance for critical infrastructure (benign: log it; suspicious: document and
monitor; criminal activity or safety risk: report to law enforcement), named
here benign-log, suspicious-monitor, report. Every action is recorded with a
wall-clock timestamp and an optional note; nothing is ever deleted.
"""

from dataclasses import dataclass, field

STATES = ("NEW", "ACKNOWLEDGED", "CLASSIFIED", "DISPOSITION", "CLOSED")
CLASSIFICATIONS = ("friendly", "unknown", "suspicious")
DISPOSITIONS = ("benign-log", "suspicious-monitor", "report")

# action -> (states it is allowed from, state after it)
ACTIONS = {
    "acknowledge": (("NEW",), "ACKNOWLEDGED"),
    "classify": (("ACKNOWLEDGED", "CLASSIFIED"), "CLASSIFIED"),
    "dispose": (("CLASSIFIED", "DISPOSITION"), "DISPOSITION"),
    "close": (("DISPOSITION",), "CLOSED"),
    "reopen": (("CLOSED",), "ACKNOWLEDGED"),
    "note": (STATES, None),                    # a note never changes state
}


class WorkflowError(ValueError):
    pass


@dataclass
class ContactWorkflow:
    contact_id: str
    state: str = "NEW"
    classification: str | None = None
    disposition: str | None = None
    history: list[dict] = field(default_factory=list)

    def apply(self, action: str, wall_time: float, note: str = "",
              classification: str | None = None, disposition: str | None = None) -> dict:
        """Apply one action; returns the logged action record. Raises WorkflowError."""
        if action not in ACTIONS:
            raise WorkflowError(f"unknown action {action!r}")
        allowed, nxt = ACTIONS[action]
        if self.state not in allowed:
            raise WorkflowError(f"cannot {action} a contact in state {self.state}")
        if action == "classify":
            if classification not in CLASSIFICATIONS:
                raise WorkflowError(f"classification must be one of {CLASSIFICATIONS}")
            self.classification = classification
        if action == "dispose":
            if disposition not in DISPOSITIONS:
                raise WorkflowError(f"disposition must be one of {DISPOSITIONS}")
            self.disposition = disposition
        before = self.state
        self.state = nxt or self.state
        record = dict(wall_time=wall_time, contact_id=self.contact_id, action=action,
                      from_state=before, to_state=self.state, note=note,
                      classification=self.classification, disposition=self.disposition)
        self.history.append(record)
        return record

    def summary(self) -> dict:
        return dict(state=self.state, classification=self.classification,
                    disposition=self.disposition,
                    next_actions=[a for a, (frm, _) in ACTIONS.items() if self.state in frm],
                    history=self.history[-20:])
