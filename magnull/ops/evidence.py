"""Evidence: a rolling IQ ring buffer, and SigMF snapshots of +/-N s around alerts.

The ring keeps the most recent IQ blocks up to a byte budget. When an alert is
raised at stream time t, a save is queued; once the ring holds samples up to
t + N, the window [t - N, t + N] is written as a SigMF pair (ci16_le, half the
size of complex64) under data/evidence/, and the SHA-256 of the data file goes
into both the .sigmf-meta file and the evidence table. Anyone can re-hash the
file later and compare: that is what makes it evidence rather than a picture.

Saves are rate-limited (one per contact per `min_gap_s`, at most `max_files`)
so a busy scene cannot fill the disk.
"""

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class IqRing:
    """Most recent IQ blocks, each tagged with its stream start time."""

    def __init__(self, sample_rate_hz: float, budget_bytes: int = 64 << 20):
        self.fs = sample_rate_hz
        self.budget = budget_bytes
        self.blocks: deque[tuple[float, np.ndarray]] = deque()
        self.bytes = 0

    def push(self, t0_s: float, iq: np.ndarray) -> None:
        iq = np.asarray(iq, dtype=np.complex64)
        self.blocks.append((t0_s, iq))
        self.bytes += iq.nbytes
        while self.bytes > self.budget and len(self.blocks) > 1:
            _, old = self.blocks.popleft()
            self.bytes -= old.nbytes

    @property
    def span(self) -> tuple[float, float]:
        if not self.blocks:
            return (0.0, 0.0)
        t0, _ = self.blocks[0]
        tl, last = self.blocks[-1]
        return t0, tl + len(last) / self.fs

    @property
    def capacity_s(self) -> float:
        return self.budget / (8 * self.fs)

    def extract(self, t_a: float, t_b: float) -> tuple[float, np.ndarray]:
        """Samples covering [t_a, t_b] (clipped to what the ring holds)."""
        parts, start = [], None
        for t0, iq in self.blocks:
            t1 = t0 + len(iq) / self.fs
            if t1 <= t_a or t0 >= t_b:
                continue
            i0 = max(0, int(round((t_a - t0) * self.fs)))
            i1 = min(len(iq), int(round((t_b - t0) * self.fs)))
            if start is None:
                start = t0 + i0 / self.fs
            parts.append(iq[i0:i1])
        if not parts:
            return t_a, np.zeros(0, np.complex64)
        return start, np.concatenate(parts)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sigmf_ci16(base: Path, iq: np.ndarray, fs: float, centre: float, t0_s: float,
                     description: str, annotation: dict) -> tuple[Path, Path, str]:
    """Write <base>.sigmf-data (ci16_le) and <base>.sigmf-meta; return paths and SHA-256."""
    base.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(np.concatenate([iq.real, iq.imag])))) if iq.size else 1.0
    scale = 32767.0 / max(peak, 1e-12)
    inter = np.empty(2 * iq.size, dtype=np.float32)
    inter[0::2], inter[1::2] = iq.real * scale, iq.imag * scale
    data = base.with_suffix(".sigmf-data")
    np.clip(np.round(inter), -32768, 32767).astype("<i2").tofile(data)
    digest = sha256_file(data)
    meta = {
        "global": {"core:datatype": "ci16_le", "core:sample_rate": fs, "core:version": "1.0.0",
                   "core:description": description, "core:recorder": "MAG_NULL (receive only)",
                   "magnull:sha256": digest, "magnull:scale": scale,
                   "magnull:stream_t0_s": t0_s},
        "captures": [{"core:sample_start": 0, "core:frequency": centre}],
        "annotations": [annotation],
    }
    meta_path = base.with_suffix(".sigmf-meta")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path, data, digest


@dataclass
class Pending:
    t_s: float
    contact_id: str
    alert_type: str
    reason: str


class EvidenceRecorder:
    def __init__(self, out_dir: Path, half_window_s: float = 0.02, min_gap_s: float = 10.0,
                 max_files: int = 100):
        self.out_dir = Path(out_dir)
        self.half = half_window_s
        self.min_gap_s = min_gap_s
        self.max_files = max_files
        self.ring: IqRing | None = None
        self.centre = 0.0
        self.pending: list[Pending] = []
        self.last_save: dict[str, float] = {}
        self.saved = 0

    def reset(self, sample_rate_hz: float, centre_hz: float) -> None:
        self.ring = IqRing(sample_rate_hz)
        self.centre = centre_hz
        self.pending.clear()

    def request(self, t_s: float, contact_id: str, alert_type: str, reason: str) -> bool:
        """Queue a save for an alert, unless rate limits say no."""
        if self.saved >= self.max_files:
            return False
        last = self.last_save.get(contact_id)
        if last is not None and t_s - last < self.min_gap_s:
            return False
        self.last_save[contact_id] = t_s
        self.pending.append(Pending(t_s, contact_id, alert_type, reason))
        return True

    def push(self, t0_s: float, iq: np.ndarray, session: int) -> list[dict]:
        """Add a block; write every pending save whose window is now complete."""
        if self.ring is None:
            return []
        self.ring.push(t0_s, iq)
        half = min(self.half, 0.4 * self.ring.capacity_s)
        _, have_to = self.ring.span
        done, keep = [], []
        for p in self.pending:
            if have_to < p.t_s + half:
                keep.append(p)
                continue
            start, samples = self.ring.extract(p.t_s - half, p.t_s + half)
            if not samples.size:
                continue
            stamp = time.strftime("%Y%m%d-%H%M%S")
            # no dots in the stem: Path.with_suffix would treat ".279" as an extension
            t_tag = f"{p.t_s:.6f}".replace(".", "p")
            base = self.out_dir / f"{stamp}_s{session}_{p.contact_id}_{p.alert_type}_t{t_tag}"
            ann = {"core:sample_start": int(round((p.t_s - start) * self.ring.fs)),
                   "core:sample_count": 1, "core:label": p.alert_type,
                   "core:comment": f"{p.contact_id}: {p.reason}"}
            meta, data, digest = write_sigmf_ci16(
                base, samples, self.ring.fs, self.centre, start,
                f"MAG_NULL evidence: {p.alert_type} for {p.contact_id} at stream t={p.t_s:.3f} s", ann)
            self.saved += 1
            done.append(dict(session=session, t_s=p.t_s, contact_id=p.contact_id,
                             alert_type=p.alert_type, t0_s=start,
                             t1_s=start + samples.size / self.ring.fs, meta_path=str(meta),
                             data_path=str(data), sha256=digest, n_samples=int(samples.size)))
        self.pending = keep
        return done
