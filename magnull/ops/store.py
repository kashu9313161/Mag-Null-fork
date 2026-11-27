"""SQLite persistence for the operator layer: data/magnull.db (gitignored).

Tables: sessions, contacts (latest snapshot per contact), contact_snapshots (one
per contact per second of stream time, for history/replay), bursts, alerts,
actions (operator workflow log), evidence (SigMF files + SHA-256), allowlist.
One connection shared by the pipeline worker thread and the API thread, guarded
by a lock; Python's built-in sqlite3, no extra dependency.
"""

import csv
import io
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY, started REAL, source TEXT,
    description TEXT, sample_rate_hz REAL, centre_freq_hz REAL);
CREATE TABLE IF NOT EXISTS contacts (contact_id TEXT PRIMARY KEY, session INTEGER,
    first_heard_s REAL, last_heard_s REAL, state TEXT, snapshot TEXT);
CREATE TABLE IF NOT EXISTS contact_snapshots (session INTEGER, t_s REAL, contact_id TEXT,
    snapshot TEXT);
CREATE INDEX IF NOT EXISTS snap_t ON contact_snapshots (session, t_s);
CREATE TABLE IF NOT EXISTS bursts (session INTEGER, contact_id TEXT, start_s REAL, end_s REAL,
    freq_hz REAL, bandwidth_hz REAL, snr_db REAL, peak_power_db REAL);
CREATE INDEX IF NOT EXISTS burst_t ON bursts (session, start_s);
CREATE TABLE IF NOT EXISTS alerts (session INTEGER, t_s REAL, contact_id TEXT, type TEXT,
    severity TEXT, reason TEXT, suppressed INTEGER);
CREATE TABLE IF NOT EXISTS actions (wall_time REAL, contact_id TEXT, action TEXT,
    from_state TEXT, to_state TEXT, note TEXT, classification TEXT, disposition TEXT);
CREATE TABLE IF NOT EXISTS evidence (id INTEGER PRIMARY KEY, session INTEGER, t_s REAL,
    contact_id TEXT, alert_type TEXT, t0_s REAL, t1_s REAL, meta_path TEXT, data_path TEXT,
    sha256 TEXT, n_samples INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS allowlist (id INTEGER PRIMARY KEY, label TEXT, fingerprint TEXT,
    created REAL);
"""

EXPORTABLE = ("contacts", "bursts", "alerts", "actions", "evidence", "allowlist", "sessions")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def _exec(self, sql: str, args=(), many: bool = False) -> sqlite3.Cursor:
        with self.lock:
            cur = self.db.executemany(sql, args) if many else self.db.execute(sql, args)
            self.db.commit()
            return cur

    def _rows(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---------------------------------------------------------------- writes
    def new_session(self, source: str, description: str, fs: float, centre: float) -> int:
        cur = self._exec("INSERT INTO sessions (started, source, description, sample_rate_hz, "
                         "centre_freq_hz) VALUES (?,?,?,?,?)",
                         (time.time(), source, description, fs, centre))
        return int(cur.lastrowid)

    def record_frame(self, session: int, t_s: float, snaps: list[dict], bursts: list[dict],
                     alerts: list[dict], snapshot_due: list[str]) -> None:
        with self.lock:
            db = self.db
            db.executemany(
                "INSERT INTO bursts VALUES (?,?,?,?,?,?,?,?)",
                [(session, b.get("contact_id"), b["start_s"], b["end_s"], b["freq_hz"],
                  b["bandwidth_hz"], b["snr_db"], b["peak_power_db"]) for b in bursts])
            db.executemany(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?,?)",
                [(session, a["t_s"], a["contact_id"], a["type"], a["severity"], a["reason"],
                  int(a.get("suppressed", False))) for a in alerts])
            db.executemany(
                "INSERT INTO contacts VALUES (?,?,?,?,?,?) ON CONFLICT(contact_id) DO UPDATE SET "
                "last_heard_s=excluded.last_heard_s, state=excluded.state, snapshot=excluded.snapshot",
                [(s["id"], session, s["first_heard_s"], s["last_heard_s"], s["state"],
                  json.dumps(s)) for s in snaps])
            db.executemany(
                "INSERT INTO contact_snapshots VALUES (?,?,?,?)",
                [(session, t_s, s["id"], json.dumps(s)) for s in snaps if s["id"] in snapshot_due])
            db.commit()

    def record_action(self, rec: dict) -> None:
        self._exec("INSERT INTO actions VALUES (?,?,?,?,?,?,?,?)",
                   (rec["wall_time"], rec["contact_id"], rec["action"], rec["from_state"],
                    rec["to_state"], rec["note"], rec["classification"], rec["disposition"]))

    def record_evidence(self, rec: dict) -> int:
        cur = self._exec(
            "INSERT INTO evidence (session, t_s, contact_id, alert_type, t0_s, t1_s, meta_path, "
            "data_path, sha256, n_samples, created) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rec["session"], rec["t_s"], rec["contact_id"], rec["alert_type"], rec["t0_s"],
             rec["t1_s"], rec["meta_path"], rec["data_path"], rec["sha256"], rec["n_samples"],
             time.time()))
        return int(cur.lastrowid)

    def add_allowlist(self, label: str, fingerprint: dict) -> int:
        cur = self._exec("INSERT INTO allowlist (label, fingerprint, created) VALUES (?,?,?)",
                         (label, json.dumps(fingerprint), time.time()))
        return int(cur.lastrowid)

    def remove_allowlist(self, entry_id: int) -> None:
        self._exec("DELETE FROM allowlist WHERE id = ?", (entry_id,))

    # ---------------------------------------------------------------- reads
    def allowlist(self) -> list[dict]:
        return [dict(id=r["id"], label=r["label"], created=r["created"], **json.loads(r["fingerprint"]))
                for r in self._rows("SELECT * FROM allowlist ORDER BY id")]

    def actions(self, contact_id: str | None = None) -> list[dict]:
        if contact_id:
            return self._rows("SELECT * FROM actions WHERE contact_id = ? ORDER BY wall_time",
                              (contact_id,))
        return self._rows("SELECT * FROM actions ORDER BY wall_time")

    def evidence(self, session: int | None = None) -> list[dict]:
        if session is None:
            return self._rows("SELECT * FROM evidence ORDER BY id DESC")
        return self._rows("SELECT * FROM evidence WHERE session = ? ORDER BY id DESC", (session,))

    def sessions(self) -> list[dict]:
        return self._rows("SELECT * FROM sessions ORDER BY id DESC")

    def history_range(self, session: int) -> dict:
        r = self._rows("SELECT MIN(t_s) AS t0, MAX(t_s) AS t1, COUNT(*) AS n FROM contact_snapshots "
                       "WHERE session = ?", (session,))[0]
        return dict(session=session, t0_s=r["t0"], t1_s=r["t1"], n_snapshots=r["n"])

    def history_at(self, session: int, t_s: float, window_s: float = 5.0) -> dict:
        """The picture at stream time t: each contact's latest snapshot at or before t
        (if heard within `window_s`), bursts in [t - window_s, t], alerts up to t."""
        snaps = self._rows(
            "SELECT s.snapshot FROM contact_snapshots s JOIN (SELECT contact_id, MAX(t_s) AS tm "
            "FROM contact_snapshots WHERE session = ? AND t_s <= ? GROUP BY contact_id) m "
            "ON s.contact_id = m.contact_id AND s.t_s = m.tm WHERE s.session = ?",
            (session, t_s, session))
        contacts = [json.loads(r["snapshot"]) for r in snaps]
        contacts = [c for c in contacts if c["last_heard_s"] >= t_s - window_s]
        bursts = self._rows("SELECT contact_id, start_s, end_s, freq_hz, bandwidth_hz, snr_db, "
                            "peak_power_db FROM bursts WHERE session = ? AND start_s BETWEEN ? AND ? "
                            "ORDER BY start_s", (session, t_s - window_s, t_s))
        alerts = self._rows("SELECT t_s, contact_id, type, severity, reason FROM alerts WHERE "
                            "session = ? AND t_s <= ? AND suppressed = 0 ORDER BY t_s DESC LIMIT 60",
                            (session, t_s))
        return dict(session=session, t_s=t_s, contacts=contacts, bursts=bursts, alerts=alerts)

    def export(self, table: str, fmt: str, session: int | None = None) -> tuple[str, str]:
        """(text, media type) for one table as CSV or JSON."""
        if table not in EXPORTABLE:
            raise ValueError(f"table must be one of {EXPORTABLE}")
        has_session = table in ("contacts", "bursts", "alerts", "evidence")
        if session is not None and has_session:
            rows = self._rows(f"SELECT * FROM {table} WHERE session = ?", (session,))
        else:
            rows = self._rows(f"SELECT * FROM {table}")
        if fmt == "json":
            return json.dumps(rows, indent=1), "application/json"
        if fmt != "csv":
            raise ValueError("format must be csv or json")
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return buf.getvalue(), "text/csv"
