"""Contacts from RF: association, lifecycle, hop profile, waveform type, alerts.

Scenario tests run the real pipeline (simulator -> BlockDetector -> Tracker) and
score it against ground truth through magnull.eval. Unit tests drive the Tracker
with hand-made bursts.

Metrics (computed by magnull.eval.match.association_scores over CONFIRMED and
LOST contacts):
  purity        = sum over contacts of the bursts carrying the contact's majority
                  truth label / all truth-labelled bursts in those contacts
  completeness  = mean over true emitters of (labelled bursts in the emitter's
                  best contact / all of the emitter's labelled bursts)
"""

import numpy as np
import pytest

from magnull.dsp.blocks import BlockDetector
from magnull.eval.match import association_scores
from magnull.eval.run import run_scene
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.sources.simulator import FHSSConfig, awgn
from magnull.tracking.contacts import (CONFIRMED, LOST, QUIET, TENTATIVE, IdAllocator,
                                       Tracker, TrackerParams)
from magnull.tracking.profile import (MIN_BURSTS_FOR_PROFILE, TrackedBurst, hop_profile,
                                      waveform_type)

# ------------------------------------------------------------------ demo scenario


@pytest.fixture(scope="module")
def demo10():
    """1.5 s of the demo scene with every emitter at 10 dB in-band SNR."""
    src = SimulatorSource(demo=demo_scene(seed=0, snr_db=10))
    res = run_scene(src, 1.5)
    snaps = res.tracker.snapshots(res.duration_s, include_tentative=False)
    matches = {m["contact_id"]: m for m in res.evaluator.matches(snaps, src.truth_params())}
    return src, res, snaps, matches


def confirmed_ids(res):
    return [c.id for c in res.tracker.active if c.state != TENTATIVE] + [c.id for c in res.tracker.lost]


def test_two_hoppers_give_two_hopper_contacts(demo10):
    _, res, snaps, matches = demo10
    hoppers = [s for s in snaps if s["waveform_type"] == "narrowband_hopper"]
    assert len(hoppers) == 2
    assert {matches[s["id"]]["truth_emitter_id"] for s in hoppers} == {"hopper-A", "hopper-B"}
    assert len(confirmed_ids(res)) == 3            # the two hoppers + the oven, nothing else


def test_association_purity_and_completeness_at_10db(demo10):
    _, res, _, _ = demo10
    scores = association_scores(res.evaluator, confirmed_ids(res))
    assert scores["purity"] >= 0.95
    assert scores["completeness"] >= 0.95
    assert min(scores["completeness_per_emitter"].values()) >= 0.95


def test_oven_is_its_own_swept_interferer_contact(demo10):
    _, _, snaps, matches = demo10
    swept = [s for s in snaps if s["waveform_type"] == "swept_interferer"]
    assert len(swept) == 1
    assert matches[swept[0]["id"]]["truth_emitter_id"] == "oven"
    assert matches[swept[0]["id"]]["purity"] == 1.0


def test_hop_interval_within_5_percent_of_truth(demo10):
    _, _, snaps, matches = demo10
    for s in snaps:
        m = matches[s["id"]]
        if m["truth_emitter_id"] in ("hopper-A", "hopper-B"):
            assert m["hop_interval_error"] < 0.05, m
            assert s["hop_profile"]["active_channels"] == {"hopper-A": 6, "hopper-B": 11}[
                m["truth_emitter_id"]]


def test_demo_raises_only_confirmation_alerts(demo10):
    _, res, _, _ = demo10
    assert sorted(a.type for a in res.alerts) == ["new_confirmed"] * 3


def test_noise_only_gives_no_confirmed_contacts_in_60_s():
    """60 s of receiver noise at the RTL-SDR rate (2.4 MS/s) through detection + tracking."""
    fs, block = 2.4e6, 0.5
    rng = np.random.default_rng(11)
    det, tracker = BlockDetector(fs), Tracker()
    confirmed = set()
    for k in range(int(60 / block)):
        res = det.process(awgn(int(block * fs), 1.0, rng), k * block)
        _, alerts = tracker.update([TrackedBurst.from_burst(b) for b in res.bursts],
                                   (k + 1) * block)
        confirmed |= {a.contact_id for a in alerts if a.type == "new_confirmed"}
    assert confirmed == set()


def test_transmitter_stops_goes_quiet_then_lost_on_time():
    """A hopper transmits for 0.3 s and stops. QUIET must follow after
    max(5 x hop interval, 0.1 s) of silence and LOST after 2 s, each within one
    tracker step."""
    fs, step = 2.4e6, 0.01
    cfg = FHSSConfig(channels_hz=tuple(np.linspace(-0.9e6, 0.9e6, 8)), hop_interval_s=10e-3,
                     duty=0.5, symbol_rate=50e3, deviation_hz=12.5e3, snr_db=15,
                     active_s=(0.0, 0.3))
    src = SimulatorSource(sample_rate_hz=fs, emitters=[cfg], seed=2)
    det, tracker, p = BlockDetector(fs), Tracker(), TrackerParams()
    alerts, t = [], 0.0
    while t < 0.5:                                        # detect while on, and a bit after
        res = det.process(src.read(int(0.05 * fs)), t)
        bursts = [TrackedBurst.from_burst(b) for b in res.bursts]
        for k in range(5):
            lo, hi = t + k * step, t + (k + 1) * step
            batch = [b for b in bursts if lo <= b.start_s < hi or (k == 0 and b.start_s < lo)]
            alerts += tracker.update(batch, hi)[1]
        t += 0.05
    while t < 3.0:                                        # silence: nothing to detect
        t += step
        alerts += tracker.update([], t)[1]
    contact = (tracker.lost or [None])[0]
    assert contact is not None and contact.state == LOST
    last = contact.last_heard_s
    assert last == pytest.approx(0.295, abs=0.01)         # last hop: 0.29 + 5 ms dwell
    quiet = [a for a in alerts if a.type == "contact_quiet"]
    lost = [a for a in alerts if a.type == "contact_lost"]
    assert len(quiet) == 1 and len(lost) == 1
    quiet_after = max(p.quiet_k * 10e-3, p.quiet_min_s)
    assert quiet[0].t_s - last == pytest.approx(quiet_after, abs=step + 1e-9)
    assert lost[0].t_s - last == pytest.approx(p.lost_after_s, abs=step + 1e-9)


# ------------------------------------------------------------------ unit tests


def burst(t, bw=200e3, dur=2e-3, f=0.0, snr=12.0, extent=None):
    return TrackedBurst(t, t + dur, f, bw, snr, -40.0, extent if extent is not None else 0.4 * bw)


def test_simultaneous_bursts_go_to_different_contacts_by_shape():
    tr = Tracker()
    for k in range(4):                                   # build two contacts
        t = k * 5e-3
        tr.update([burst(t, bw=500e3, dur=4e-3), burst(t + 1e-3, bw=100e3, dur=1.5e-3)], t + 5e-3)
    wide, narrow = sorted(tr.active, key=lambda c: -c.medians(20)[0])
    pairs, _ = tr.update([burst(0.0205, bw=100e3, dur=1.5e-3),     # listed narrow first
                          burst(0.0200, bw=500e3, dur=4e-3)], 0.025)
    got = {round(b.bandwidth_hz): cid for b, cid in pairs}
    assert got == {500000: wide.id, 100000: narrow.id}


def test_time_overlap_with_previous_burst_is_impossible():
    tr = Tracker()
    tr.update([burst(0.0, dur=4e-3)], 0.001)
    c = tr.active[0]
    assert tr.cost(c, burst(0.002, dur=4e-3)) >= 1e9      # would overlap 2 of 4 ms
    assert tr.cost(c, burst(0.005, dur=4e-3)) < 16


def test_shape_mismatch_fails_the_gate():
    tr = Tracker()
    tr.update([burst(0.0, bw=200e3, dur=2e-3)], 0.003)
    c = tr.active[0]
    assert tr.cost(c, burst(0.005, bw=2e6, dur=2e-3)) >= 1e9   # 10x wider
    assert tr.cost(c, burst(0.005, bw=200e3, dur=20e-3)) >= 1e9  # 10x longer


def test_m_of_n_confirmation_and_tentative_drop():
    p = TrackerParams()
    tr = Tracker(p)
    tr.update([burst(0.0)], 0.005)
    tr.update([burst(0.025)], 0.03)                       # look 1
    assert tr.active[0].state == TENTATIVE
    _, alerts = tr.update([burst(0.045)], 0.05)           # look 2 -> 3 of first 4 looks
    assert tr.active[0].state == CONFIRMED and alerts[0].type == "new_confirmed"
    lone = Tracker(p)
    lone.update([burst(0.0)], 0.005)
    lone.update([], p.confirm_n * p.look_s + 0.01)        # N looks pass with 1 hit
    assert lone.active == []                              # dropped quietly, no alert
    assert list(lone.alerts) == []


def test_quiet_contact_resumes_and_ids_are_never_reused():
    ids = IdAllocator()
    tr = Tracker(ids=ids)
    for k in range(10):                                   # 0-45 ms: three 20 ms looks
        tr.update([burst(k * 5e-3)], k * 5e-3 + 3e-3)
    c = tr.active[0]
    assert c.state == CONFIRMED
    tr.update([], 0.2)
    assert c.state == QUIET
    tr.update([burst(0.21)], 0.215)
    assert c.state == CONFIRMED
    tr.retune(0.22)
    assert c.state == LOST and tr.active == []
    other = Tracker(ids=ids)                              # e.g. after a source switch
    other.update([burst(1.0)], 1.001)
    assert other.active[0].id != c.id and other.active[0].id > c.id


def test_hop_profile_needs_evidence():
    few = [burst(k * 5e-3, f=(k % 3) * 1e6) for k in range(MIN_BURSTS_FOR_PROFILE - 1)]
    prof = hop_profile(few)
    assert prof["insufficient_evidence"] is True
    assert prof["hop_interval_s"] is None and prof["active_channels"] is None
    assert waveform_type(few, prof)[0] == "unknown"


def test_hop_profile_measures_interval_channels_and_dwell():
    rng = np.random.default_rng(0)
    chans = np.linspace(-2e6, 2e6, 5)
    bursts = [burst(k * 4e-3, f=float(rng.choice(chans)), dur=3e-3) for k in range(40)
              if k % 7]                                   # every 7th hop missed
    prof = hop_profile(bursts)
    assert prof["hop_interval_s"] == pytest.approx(4e-3, rel=1e-6)
    assert prof["active_channels"] == 5
    assert prof["dwell_s"] == pytest.approx(3e-3)
    assert prof["duty_cycle"] == pytest.approx(0.75)
    assert prof["stability"] == 1.0                       # missed hops are whole multiples
    assert 0 < prof["confidence"] <= 1


@pytest.mark.parametrize("kind, make", [
    ("narrowband_hopper", lambda k: burst(k * 5e-3, f=(k % 4) * 1e6)),
    ("fixed_carrier", lambda k: burst(k * 5e-3, f=1e6)),
    ("swept_interferer", lambda k: burst(k * 20e-3, bw=3e6, dur=10e-3, extent=80e3)),
    ("wideband_ofdm", lambda k: burst(k * 10e-3, bw=10e6, extent=5e6)),
])
def test_waveform_type_from_measured_features(kind, make):
    bursts = [make(k) for k in range(16)]
    assert waveform_type(bursts, hop_profile(bursts))[0] == kind


def test_hop_profile_change_raises_an_alert():
    tr = Tracker()
    t = 0.0
    for _ in range(80):                                   # steady 5 ms hopping
        tr.update([burst(t, f=(int(t * 1e3) % 3) * 1e6)], t + 3e-3)
        t += 5e-3
    for _ in range(80):                                   # same emitter, now 2.5 ms hops
        tr.update([burst(t, f=(int(t * 1e3) % 3) * 1e6, dur=2e-3)], t + 2.2e-3)
        t += 2.5e-3
    types = [a.type for a in tr.alerts]
    assert "hop_profile_change" in types
    assert len(tr.active) == 1                            # still the same contact


def test_band_term_rejects_a_burst_a_whole_band_away():
    """P7 fix: a contact hopping on +2..+10 MHz must not take a same-shaped burst
    at -8 MHz (it did in P6: C-0003 on the 5-drone demo), but a new channel just
    past its band edge still joins."""
    tr = Tracker()
    rng = np.random.default_rng(0)
    for k in range(20):
        t = k * 5e-3
        tr.update([burst(t, f=float(rng.uniform(2e6, 10e6)))], t + 4.5e-3)
    c = tr.active[0]
    t = 20 * 5e-3
    assert tr.cost(c, burst(t, f=-8e6)) >= 1e9               # 10 MHz outside the band
    assert tr.cost(c, burst(t, f=11.0e6)) < 16               # inside the 25 % margin


def test_band_term_waits_for_enough_bursts():
    tr = Tracker()
    for k in range(5):
        t = k * 5e-3
        tr.update([burst(t, f=5e6)], t + 4.5e-3)
    assert tr.cost(tr.active[0], burst(0.025, f=-8e6)) < 16  # band not known yet
