"""Contacts from bursts: association, lifecycle and state alerts.

A *contact* is "one emitter we keep hearing": a growing list of bursts the
tracker believes come from the same transmitter. It is built from measurements
only -- burst bandwidth, duration, SNR and timing. No simulator labels, ever
(CLAUDE.md rules 1 and 10).

Association, per group of bursts that all overlap one another in time:
  1. Gate: for each (contact, burst) pair compute a normalised distance
        d^2 = (ln(bw/bw_c)/s_bw)^2 + (ln(dur/dur_c)/s_dur)^2 + ((snr-snr_c)/s_snr)^2
              + (phase/s_phase)^2          (phase term once a hop interval is known)
     where *_c are the contact's medians over its recent bursts. Logs make the
     size terms scale-free (a 2x wider burst costs the same at 100 kHz or 10 MHz).
     A burst that would overlap the contact's previous burst in time is
     impossible (one transmitter, one burst at a time) and fails the gate, as does
     d^2 > gate.
  2. Assign: bursts that overlap in time must go to different contacts, so the
     group is solved as an assignment problem with the Hungarian method
     (scipy.optimize.linear_sum_assignment) minimising total d^2.
  3. Unassigned bursts start new TENTATIVE contacts.
  4. Coalesce: two contacts with matching shape, no time overlap and a combined
     burst sequence that keeps a regular hop rhythm are merged into the older ID
     (a fast hopper can otherwise be shared between two contacts taking alternate
     hops). See `_merge_duplicates`.

Frequency is not a per-hop gate term: a hopper changes frequency every hop.
But it does stay inside its own channel BAND (P7 fix). Without any frequency
term, a contact on +2..+10 MHz would accept a same-shaped burst at -8 MHz from
another emitter, inflating its span (seen as C-0003 on the 5-drone demo: span
17.5 MHz, 15 bursts more than 3 MHz outside its 10-90 % band). So once a contact
has `band_min_bursts`, a burst outside its occupied band [p5, p95 of recent
centres] by more than a margin (25 % of the band width, at least 1 MHz) adds
((excess) / sigma_band_hz)^2 to d^2. New channels just beyond the band still
join; a burst a whole band away does not. Before/after numbers:
scripts/gate_band_check.py and tests/test_tracking.py.

Lifecycle (TENTATIVE -> CONFIRMED -> QUIET -> LOST; QUIET -> CONFIRMED on new bursts):
  * Confirm with M-of-N "looks": time after the first burst is cut into looks of
    `look_s`; a tentative contact is confirmed once M of its first N looks hold a
    burst. Otherwise it is dropped when the N looks have passed (no alert).
  * QUIET after no bursts for max(k x hop interval, quiet_min_s).
  * LOST after `lost_after_s` of silence (terminal; the ID is never reused).

Chosen values and why (see TrackerParams, scripts/tune_confirmation.py and
tests/test_tracking.py):
  * Start: MathWorks radarTracker defaults, confirm 2-of-3, delete after 5 misses.
    A "look" for an RF burst stream has no natural scan period, so it was set to
    20 ms (one 50 Hz mains cycle: the slowest repeating emitter in the scene,
    the oven, still lands a burst in every look).
  * Pure noise does not separate the rules: 60 s of noise at 2.4 MS/s through
    the detector produced no false bursts at all (Pfa 1e-6, min 6 cells), so
    tests/test_tracking.py checks that case directly. Impulsive interference
    does: scripts/tune_confirmation.py feeds random unrelated bursts to the
    tracker for 60 s. At 5 strays/s, 2-of-3 confirmed 5 spurious contacts and
    3-of-4 none; at 20 strays/s, 20 vs 5. The price on the demo scene (10 dB) is
    confirmation after ~0.044-0.070 s of stream time instead of ~0.023-0.050 s.
    3-of-4 was chosen; 4-of-5 removes a few more strays at another ~0.02 s.
  * QUIET: k = 5 mirrors the 5-miss deletion; quiet_min_s = 0.1 s keeps a fast
    hopper (5 x 3 ms = 15 ms) from flickering QUIET on a couple of missed hops.
  * LOST: 2 s of silence (ILLUSTRATIVE; long enough to ride out a short fade).
  * Gate sigmas (0.25 in ln-bandwidth, 0.30 in ln-duration, 4 dB SNR, 0.15 hop
    of phase) are deliberately several times wider than the burst-to-burst
    scatter on the demo scene (print it with `python -m scripts.plot_contacts
    --stats`), to tolerate fades and real-RF variation; the time-overlap rule and
    the Hungarian step do most of the separating. Gate 16 ~ 4 sigma overall.
"""

import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from magnull.tracking.profile import TrackedBurst, hop_profile, rf_evidence, waveform_type

TENTATIVE, CONFIRMED, QUIET, LOST = "TENTATIVE", "CONFIRMED", "QUIET", "LOST"
INF = 1e9


@dataclass(frozen=True)
class TrackerParams:
    sigma_log_bw: float = 0.25
    sigma_log_dur: float = 0.30
    sigma_snr_db: float = 4.0
    sigma_phase: float = 0.15          # fraction of a hop interval
    gate: float = 16.0
    max_overlap_frac: float = 0.25     # tolerated overlap with the previous burst
    stats_window: int = 20             # bursts used for the contact's medians
    confirm_m: int = 3
    confirm_n: int = 4
    look_s: float = 0.02
    quiet_k: float = 5.0
    quiet_min_s: float = 0.1
    lost_after_s: float = 2.0
    history_s: float = 30.0            # bursts kept per contact (stream seconds)
    max_history: int = 4000
    profile_change_interval: float = 0.20   # relative change that raises an alert
    profile_change_bandwidth: float = 0.30
    merge_window: int = 24              # recent bursts compared when merging contacts
    merge_min_stability: float = 0.8
    band_min_bursts: int = 12           # band term only once the band is known
    band_window: int = 60               # recent bursts that define the band
    band_margin_frac: float = 0.25      # free margin outside the band, x band width
    band_margin_min_hz: float = 1e6
    sigma_band_hz: float = 1e6          # beyond the margin, 1 sigma per MHz


@dataclass
class Alert:
    t_s: float
    contact_id: str
    type: str          # new_confirmed | contact_quiet | contact_lost | hop_profile_change
    severity: str      # info | warning
    reason: str


class IdAllocator:
    """Contact IDs C-0001, C-0002, ... never reused (shared across source switches)."""

    def __init__(self):
        self._n = itertools.count(1)

    def next(self) -> str:
        return f"C-{next(self._n):04d}"


@dataclass
class Contact:
    id: str
    first_heard_s: float
    bursts: deque = field(default_factory=deque)
    state: str = TENTATIVE
    n_bursts: int = 0
    looks: set = field(default_factory=set)
    baseline: dict | None = None        # hop profile at first sufficient evidence
    lost_reason: str = ""

    @property
    def last(self) -> TrackedBurst:
        return self.bursts[-1]

    @property
    def last_heard_s(self) -> float:
        return self.bursts[-1].end_s

    # Recent-burst statistics are asked for many times per update (every gate
    # cost, every merge pair check) but only change when a burst is added. They
    # are cached against the burst count and the newest burst (UI perf fix:
    # recomputing them was ~35 % of the time per block on the Tampere replay).
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def _cached(self, key: tuple, compute):
        stamp = (self.n_bursts, len(self.bursts), self.bursts[-1].start_s if self.bursts else None)
        hit = self._cache.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        value = compute()
        self._cache[key] = (stamp, value)
        return value

    def medians(self, window: int) -> tuple[float, float, float]:
        def compute():
            recent = list(itertools.islice(reversed(self.bursts), window))
            return (float(np.median([b.bandwidth_hz for b in recent])),
                    float(np.median([b.duration_s for b in recent])),
                    float(np.median([b.snr_db for b in recent])))
        return self._cached(("medians", window), compute)

    def band(self, window: int) -> tuple[float, float]:
        """Occupied band: 5th-95th percentile of recent burst centres (Hz)."""
        def compute():
            f = [b.freq_hz for b in itertools.islice(reversed(self.bursts), window)]
            lo, hi = np.percentile(f, [5, 95])
            return float(lo), float(hi)
        return self._cached(("band", window), compute)

    def hop_interval(self, window: int = 30) -> float | None:
        if len(self.bursts) < 6:
            return None

        def compute():
            starts = [b.start_s for b in itertools.islice(reversed(self.bursts), window)]
            gaps = -np.diff(starts)
            gaps = gaps[gaps > 0]
            return float(np.median(gaps)) if gaps.size else None
        return self._cached(("hop", window), compute)


class Tracker:
    def __init__(self, params: TrackerParams | None = None, ids: IdAllocator | None = None):
        self.p = params or TrackerParams()
        self.ids = ids or IdAllocator()
        self.active: list[Contact] = []
        self.lost: deque[Contact] = deque(maxlen=50)
        self.alerts: deque[Alert] = deque(maxlen=200)
        self.merged: dict[str, str] = {}     # retired contact ID -> ID it was merged into

    # ------------------------------------------------------------------ association
    def cost(self, c: Contact, b: TrackedBurst) -> float:
        """Gated association cost d^2 (INF if impossible)."""
        p, last = self.p, c.last
        overlap = min(last.end_s, b.end_s) - max(last.start_s, b.start_s)
        if b.start_s <= last.start_s or overlap > p.max_overlap_frac * min(last.duration_s,
                                                                           b.duration_s):
            return INF
        bw_c, dur_c, snr_c = c.medians(p.stats_window)
        d2 = ((np.log(max(b.bandwidth_hz, 1.0) / max(bw_c, 1.0)) / p.sigma_log_bw) ** 2
              + (np.log(max(b.duration_s, 1e-6) / max(dur_c, 1e-6)) / p.sigma_log_dur) ** 2
              + ((b.snr_db - snr_c) / p.sigma_snr_db) ** 2)
        if len(c.bursts) >= p.band_min_bursts:
            lo, hi = c.band(p.band_window)
            margin = max(p.band_margin_min_hz, p.band_margin_frac * (hi - lo))
            excess = max(0.0, lo - margin - b.freq_hz, b.freq_hz - hi - margin)
            d2 += (excess / p.sigma_band_hz) ** 2
        hop = c.hop_interval()
        if hop:
            r = (b.start_s - last.start_s) / hop
            if r > 0.5:                                 # skip the term for a near-overlap
                d2 += ((r - round(r)) / p.sigma_phase) ** 2
        return float(d2) if d2 <= p.gate else INF

    def _assign_group(self, group: list[TrackedBurst], new_alerts: list) -> list[tuple]:
        """One-to-one assignment of time-overlapping bursts to contacts."""
        pairs = []
        cands = [c for c in self.active if c.state != LOST]
        unassigned = list(range(len(group)))
        if cands:
            cost = np.array([[self.cost(c, b) for b in group] for c in cands])
            rows, cols = linear_sum_assignment(cost)
            for r, k in zip(rows, cols):
                if cost[r, k] < INF:
                    self._add(cands[r], group[k], new_alerts)
                    pairs.append((group[k], cands[r].id))
                    unassigned.remove(k)
        for k in unassigned:
            c = Contact(self.ids.next(), first_heard_s=group[k].start_s)
            self.active.append(c)
            self._add(c, group[k], new_alerts)
            pairs.append((group[k], c.id))
        return pairs

    def _add(self, c: Contact, b: TrackedBurst, new_alerts: list) -> None:
        c.bursts.append(b)
        c.n_bursts += 1
        while len(c.bursts) > self.p.max_history or (
                c.bursts and c.bursts[0].end_s < b.start_s - self.p.history_s):
            c.bursts.popleft()
        if c.state == TENTATIVE:
            c.looks.add(int((b.start_s - c.first_heard_s) // self.p.look_s))
            hits = sum(1 for k in c.looks if k < self.p.confirm_n)
            if hits >= self.p.confirm_m:
                c.state = CONFIRMED
                new_alerts.append(Alert(b.end_s, c.id, "new_confirmed", "warning",
                                        f"{hits} of the first {self.p.confirm_n} looks "
                                        f"({self.p.look_s * 1e3:.0f} ms each) held a burst"))
        elif c.state == QUIET:
            c.state = CONFIRMED

    # ------------------------------------------------------------------ update
    def update(self, bursts: list[TrackedBurst], now_s: float) -> tuple[list, list[Alert]]:
        """Associate new bursts, then advance every contact's lifecycle to now_s.

        Returns ([(burst, contact_id), ...], alerts raised in this update).
        """
        new_alerts: list[Alert] = []
        pairs: list[tuple] = []
        bursts = sorted(bursts, key=lambda b: b.start_s)
        # Groups of MUTUALLY overlapping bursts (cliques): with bursts sorted by
        # start, b overlaps every member iff it starts before the earliest end.
        # (Chaining on the latest end instead would let one long oven burst glue
        # several consecutive hops of another emitter into one "simultaneous" group.)
        group: list[TrackedBurst] = []
        group_end = np.inf
        for b in bursts:
            if group and b.start_s >= group_end:
                pairs += self._assign_group(group, new_alerts)
                group, group_end = [], np.inf
            group.append(b)
            group_end = min(group_end, b.end_s)
        if group:
            pairs += self._assign_group(group, new_alerts)

        self._merge_duplicates()
        self._lifecycle(now_s, new_alerts)
        self._check_profiles(now_s, new_alerts)
        self.alerts.extend(new_alerts)
        return pairs, new_alerts

    def _merge_duplicates(self) -> None:
        """Coalesce two contacts that are really one emitter.

        A fast hopper can end up shared between two contacts that take alternate
        hops, or restart as a new contact after a burst of collisions. Two contacts
        are merged (into the older ID; the younger ID is retired, never reused) when
          * their shape medians match: d^2 (bandwidth, duration, SNR terms) <= gate / 4,
          * their recent bursts never overlap in time (one transmitter), and
          * the combined sequence keeps a regular rhythm: hop-profile stability
            >= merge_min_stability and not worse than the better of the two.
        Two different emitters with different hop rhythms fail the last test even
        if their shapes are alike.
        """
        merged = True
        while merged:
            merged = False
            cands = [c for c in self.active if len(c.bursts) >= 4]
            for i, a in enumerate(cands):
                for b in cands[i + 1:]:
                    if self._same_emitter(a, b):
                        keep, gone = (a, b) if a.first_heard_s <= b.first_heard_s else (b, a)
                        self._absorb(keep, gone)
                        merged = True
                        break
                if merged:
                    break

    def _same_emitter(self, a: Contact, b: Contact) -> bool:
        p = self.p
        bw_a, dur_a, snr_a = a.medians(p.stats_window)
        bw_b, dur_b, snr_b = b.medians(p.stats_window)
        d2 = ((np.log(bw_a / bw_b) / p.sigma_log_bw) ** 2
              + (np.log(dur_a / dur_b) / p.sigma_log_dur) ** 2
              + ((snr_a - snr_b) / p.sigma_snr_db) ** 2)
        if d2 > p.gate / 4:
            return False
        recent = sorted(list(a.bursts)[-p.merge_window:] + list(b.bursts)[-p.merge_window:],
                        key=lambda x: x.start_s)
        for x, y in zip(recent, recent[1:]):
            if y.start_s < x.end_s - p.max_overlap_frac * min(x.duration_s, y.duration_s):
                return False
        both = hop_profile(recent)
        if both["insufficient_evidence"]:
            return False
        own = [hop_profile(list(c.bursts)[-p.merge_window:]) for c in (a, b)]
        best = max((o["stability"] or 0.0) for o in own)
        return both["stability"] >= max(p.merge_min_stability, best - 0.05)

    def _absorb(self, keep: Contact, gone: Contact) -> None:
        merged = sorted(list(keep.bursts) + list(gone.bursts), key=lambda x: x.start_s)
        keep.bursts = deque(merged[-self.p.max_history:])
        keep.n_bursts += gone.n_bursts
        keep.first_heard_s = min(keep.first_heard_s, gone.first_heard_s)
        if TENTATIVE in (keep.state, gone.state) and keep.state == gone.state:
            keep.looks |= gone.looks             # both still tentative: pool the evidence
        else:
            keep.state = CONFIRMED               # lifecycle re-checks QUIET right after
        self.active.remove(gone)
        self.merged[gone.id] = keep.id

    def _lifecycle(self, now_s: float, new_alerts: list) -> None:
        p = self.p
        for c in list(self.active):
            silent = now_s - c.last_heard_s
            if c.state == TENTATIVE:
                if now_s - c.first_heard_s > p.confirm_n * p.look_s:
                    self.active.remove(c)             # never confirmed: dropped quietly
                continue
            if silent > p.lost_after_s:
                self._lose(c, now_s, f"no bursts for {silent:.2f} s "
                                     f"(limit {p.lost_after_s:.1f} s)", new_alerts)
                continue
            hop = c.hop_interval()
            quiet_after = max(p.quiet_k * hop, p.quiet_min_s) if hop else p.quiet_min_s
            if c.state == CONFIRMED and silent > quiet_after:
                c.state = QUIET
                new_alerts.append(Alert(now_s, c.id, "contact_quiet", "info",
                                        f"no bursts for {silent * 1e3:.0f} ms "
                                        f"(limit {quiet_after * 1e3:.0f} ms)"))

    def _lose(self, c: Contact, now_s: float, reason: str, new_alerts: list) -> None:
        c.state = LOST
        c.lost_reason = reason
        self.active.remove(c)
        self.lost.appendleft(c)
        new_alerts.append(Alert(now_s, c.id, "contact_lost", "info", reason))

    def _check_profiles(self, now_s: float, new_alerts: list) -> None:
        """Alert when a confirmed contact's hop interval or bandwidth shifts."""
        p = self.p
        for c in self.active:
            if c.state != CONFIRMED or c.n_bursts % 8:      # re-check every 8th burst
                continue
            prof = hop_profile(list(c.bursts)[-64:])
            if prof["insufficient_evidence"]:
                continue
            bw = float(np.median([b.bandwidth_hz for b in list(c.bursts)[-64:]]))
            if c.baseline is None:
                c.baseline = dict(hop=prof["hop_interval_s"], bw=bw)
                continue
            d_hop = abs(prof["hop_interval_s"] - c.baseline["hop"]) / c.baseline["hop"]
            d_bw = abs(bw - c.baseline["bw"]) / c.baseline["bw"]
            if d_hop > p.profile_change_interval or d_bw > p.profile_change_bandwidth:
                new_alerts.append(Alert(now_s, c.id, "hop_profile_change", "warning",
                                        f"hop interval {c.baseline['hop'] * 1e3:.2f} -> "
                                        f"{prof['hop_interval_s'] * 1e3:.2f} ms, bandwidth "
                                        f"{c.baseline['bw'] / 1e3:.0f} -> {bw / 1e3:.0f} kHz"))
                c.baseline = dict(hop=prof["hop_interval_s"], bw=bw)

    def retune(self, now_s: float) -> list[Alert]:
        """The receiver moved: every contact is lost (its frequencies mean nothing now)."""
        new_alerts: list[Alert] = []
        for c in list(self.active):
            if c.state == TENTATIVE:
                self.active.remove(c)
            else:
                self._lose(c, now_s, "receiver retuned", new_alerts)
        self.alerts.extend(new_alerts)
        return new_alerts

    # ------------------------------------------------------------------ output
    def resolve(self, contact_id: str) -> str:
        """Follow merges: the ID that a (possibly retired) contact ID now lives under."""
        seen = set()
        while contact_id in self.merged and contact_id not in seen:
            seen.add(contact_id)
            contact_id = self.merged[contact_id]
        return contact_id

    def find(self, contact_id: str) -> Contact | None:
        return next((c for c in itertools.chain(self.active, self.lost)
                     if c.id == contact_id), None)

    def snapshot(self, c: Contact, now_s: float) -> dict:
        """ContactSnapshot fields (see magnull/api/schemas.py) for one contact."""
        bursts = list(c.bursts)
        prof = hop_profile(bursts[-200:])
        wtype, wreason = waveform_type(bursts[-200:], prof)
        return dict(
            id=c.id, state=c.state, first_heard_s=c.first_heard_s,
            last_heard_s=c.last_heard_s, n_bursts=c.n_bursts,
            waveform_type=wtype, waveform_reason=wreason,
            rf=rf_evidence(bursts, now_s), hop_profile=prof,
            classification=None, location=None, risk=None, operator=None,
            unavailable={
                "classification": "needs ML classifier (P8)",
                "location": "needs multi-sensor geolocation (P9); one receiver cannot locate",
                "risk": "risk scoring arrives in P7",
                "operator": "operator workflow arrives in P7",
                "serial_number": "not available: passive signal analysis (no decoding)",
            },
        )

    def snapshots(self, now_s: float, include_tentative: bool = True) -> list[dict]:
        return [self.snapshot(c, now_s) for c in self.active
                if include_tentative or c.state != TENTATIVE]
