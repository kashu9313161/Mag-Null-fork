"""Drone-count presets (1 / 5 / many) and how the tracker copes with them."""

import itertools
import math

import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig
from magnull.eval.match import association_scores
from magnull.eval.run import run_scene
from magnull.sources.demo import SCENES, demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.sources.simulator import FHSSConfig, _gfsk_obw
from magnull.tracking.contacts import CONFIRMED, TENTATIVE, Tracker
from magnull.tracking.profile import TrackedBurst


def hoppers(scene):
    return [e for e in scene.emitters if isinstance(e, FHSSConfig)]


@pytest.mark.parametrize("name, n", SCENES.items())
def test_presets_have_the_right_number_of_drones(name, n):
    scene = demo_scene(n_drones=n)
    hs = hoppers(scene)
    assert len(hs) == n
    assert len({h.label for h in hs}) == n
    assert set(scene.trajectories) == {e.label for e in scene.emitters}
    for h in hs:
        assert all(abs(f) <= 9.6e6 for f in h.channels_hz)          # inside +/-10 MHz
        if h.label not in ("hopper-A", "hopper-B"):
            assert all(abs(f) >= 2.5e6 for f in h.channels_hz)      # clear of the oven


def test_every_drone_has_a_distinct_fingerprint():
    """Bandwidth or dwell differs by >= 1.5x between any two drones: those are
    the measurements the tracker associates on."""
    hs = hoppers(demo_scene(n_drones=SCENES["many"]))
    for a, b in itertools.combinations(hs, 2):
        bw = abs(math.log(_gfsk_obw(20e6, a.symbol_rate, a.deviation_hz, a.bt)
                          / _gfsk_obw(20e6, b.symbol_rate, b.deviation_hz, b.bt)))
        dwell = abs(math.log((a.hop_interval_s * a.duty) / (b.hop_interval_s * b.duty)))
        assert max(bw, dwell) >= math.log(1.5), (a.label, b.label)


def test_five_drones_are_tracked_at_default_snr():
    """5-drone preset, default SNRs (12-15 dB), 1 s of stream. Thresholds are a
    little below what scripts/scene_sizes.py measured (purity 0.947,
    completeness 0.917) to leave room for seed-to-seed variation."""
    src = SimulatorSource(demo=demo_scene(seed=0, n_drones=5))
    res = run_scene(src, 1.0)
    tr = res.tracker
    ids = [c.id for c in tr.active if c.state != TENTATIVE] + [c.id for c in tr.lost]
    scores = association_scores(res.evaluator, ids)
    assert scores["purity"] >= 0.90
    assert scores["completeness"] >= 0.85
    snaps = [s for s in tr.snapshots(res.duration_s) if s["id"] in ids]
    matches = res.evaluator.matches(snaps, src.truth_params())
    matched = {m["truth_emitter_id"] for m in matches}
    assert {f"hopper-{c}" for c in "ABCDE"} <= matched              # every drone found
    best = {}
    for m in matches:                                               # largest contact per drone
        if (m["truth_emitter_id"] or "").startswith("hopper"):
            k = m["truth_emitter_id"]
            if k not in best or m["n_labelled"] > best[k]["n_labelled"]:
                best[k] = m
    assert all(m["hop_interval_error"] < 0.05 for m in best.values()), best


def test_interleaved_split_contacts_are_merged():
    """Two contacts that each took every other hop of one emitter become one."""
    tr = Tracker()
    a, b = tr.ids.next(), tr.ids.next()
    from magnull.tracking.contacts import Contact
    ca, cb = Contact(a, 0.0), Contact(b, 0.0025)
    for k in range(24):
        t = k * 2.5e-3
        burst = TrackedBurst(t, t + 1e-3, (k % 5) * 1e6, 400e3, 12.0, -40.0, 160e3)
        (ca if k % 2 == 0 else cb).bursts.append(burst)
    ca.n_bursts = cb.n_bursts = 12
    ca.state = cb.state = CONFIRMED
    tr.active = [ca, cb]
    tr.update([], 0.061)
    assert len(tr.active) == 1 and tr.active[0].id == a          # older ID survives
    assert tr.merged == {b: a}
    assert tr.active[0].n_bursts == 24


def test_different_rhythms_with_similar_shape_are_not_merged():
    tr = Tracker()
    from magnull.tracking.contacts import Contact
    ca, cb = Contact(tr.ids.next(), 0.0), Contact(tr.ids.next(), 0.0011)
    for k in range(24):
        ca.bursts.append(TrackedBurst(k * 5e-3, k * 5e-3 + 1e-3, 0.0, 400e3, 12, -40, 160e3))
        t = 0.0011 + k * 3.7e-3
        cb.bursts.append(TrackedBurst(t, t + 1e-3, 2e6, 400e3, 12, -40, 160e3))
    ca.state = cb.state = CONFIRMED
    tr.active = [ca, cb]
    tr.update([], 0.12)
    assert len(tr.active) == 2


def test_api_switches_scene_and_rejects_unknown_ones():
    with TestClient(create_app(LiveConfig())) as client:
        st = client.get("/source").json()
        assert st["scene"] == "5" and st["scene_options"] == ["1", "5", "many"]
        st = client.post("/source", json=dict(kind="simulator", scene="1")).json()
        assert st["scene"] == "1" and "1 illustrative drone" in st["description"]
        st = client.post("/source", json=dict(kind="simulator", scene="many")).json()
        assert st["scene"] == "many" and "10 illustrative drones" in st["description"]
        assert client.post("/source", json=dict(kind="simulator", scene="3")).status_code == 422
