"""Evaluation module (simulator only) and the contacts API."""

import time
from collections import Counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig, LiveSession
from magnull.api.schemas import ContactDetail, Frame, Site
from magnull.eval.match import Evaluator, association_scores, label_burst
from magnull.sources.replay import write_cu8
from magnull.sources.simulated import SimulatorSource
from magnull.sources.simulator import TruthBurst, hopping_signal
from magnull.tracking.profile import TrackedBurst

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


def tb(t, f, bw=200e3, dur=2e-3):
    return TrackedBurst(t, t + dur, f, bw, 10.0, -40.0, 80e3)


# ------------------------------------------------------------------ eval


def test_label_burst_needs_time_overlap_and_frequency_inside_band():
    truth = {"A": [TruthBurst(0.0, 0.004, 1e6, 500e3)], "B": [TruthBurst(0.001, 0.003, 3e6, 100e3)]}
    assert label_burst(tb(0.0005, 1.1e6), truth) == "A"
    assert label_burst(tb(0.0015, 3.0e6), truth) == "B"
    assert label_burst(tb(0.0005, 2.0e6), truth) is None          # between the emitters
    assert label_burst(tb(0.0100, 1.0e6), truth) is None          # no time overlap


def test_association_scores_by_hand():
    ev = Evaluator()
    ev.by_contact["C-1"] = Counter({"A": 9, "B": 1})    # 9 of 10 pure
    ev.by_contact["C-2"] = Counter({"B": 8})
    ev.by_contact["C-3"] = Counter({"A": 1})            # a split-off piece of A
    s = association_scores(ev, ["C-1", "C-2", "C-3"])
    assert s["purity"] == pytest.approx((9 + 8 + 1) / 19)
    assert s["completeness_per_emitter"] == {"A": pytest.approx(9 / 10), "B": pytest.approx(8 / 9)}


def test_live_frames_carry_eval_and_truth_tracks_for_the_simulator_only(tmp_path):
    sim = LiveSession(LiveConfig(site=DELHI), SimulatorSource(seed=0))
    try:
        frames = [sim.next_frame() for _ in range(60)]  # 3 blocks = 150 ms of stream
    finally:
        sim.close()
    last = frames[-1]
    assert {c.state for c in last.contacts} >= {"CONFIRMED"}
    assert last.eval and {m.truth_emitter_id for m in last.eval} >= {"hopper-A", "hopper-B"}
    assert all(t.position.provenance == "simulated_truth" for t in last.sim_truth_tracks)
    assert any(a.type == "new_confirmed" for f in frames for a in f.alerts)

    iq, _ = hopping_signal(2.4e6, 0.5, 5e-3, (-500e3, 0.0, 500e3), symbol_rate=50e3,
                           deviation_hz=12.5e3)
    write_cu8(tmp_path / "x.cu8", iq / (4 * np.std(iq)))
    from magnull.sources.replay import FileReplaySource
    rep = LiveSession(LiveConfig(site=DELHI), FileReplaySource(tmp_path / "x.cu8", 2.4e6))
    try:
        f = rep.next_frame()
    finally:
        rep.close()
    assert f.eval is None and f.sim_truth_tracks is None


# ------------------------------------------------------------------ API


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(LiveConfig(site=DELHI))) as c:
        yield c


def wait_for_contacts(client, n=3, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        cs = client.get("/contacts").json()
        if len(cs) >= n:
            return cs
        time.sleep(0.3)
    raise AssertionError(f"fewer than {n} confirmed contacts after {timeout} s: {cs}")


def test_get_contacts_and_contact_detail(client):
    contacts = wait_for_contacts(client)
    ids = [c["id"] for c in contacts]
    assert all(i.startswith("C-") for i in ids) and len(set(ids)) == len(ids)
    assert all(c["location"] is None and "location" in c["unavailable"] for c in contacts)
    detail = ContactDetail.model_validate(client.get(f"/contacts/{ids[0]}").json())
    assert detail.contact.id == ids[0]
    assert detail.bursts and detail.channel_histogram and detail.power_series
    assert sum(n for _, n in detail.channel_histogram) == len(detail.bursts)
    assert client.get("/contacts/C-9999").status_code == 404


def test_alerts_endpoint_lists_confirmations(client):
    wait_for_contacts(client)
    alerts = client.get("/alerts").json()
    assert any(a["type"] == "new_confirmed" for a in alerts)


def test_websocket_frames_validate_with_contacts(client):
    wait_for_contacts(client)
    with client.websocket_connect("/ws/live") as ws:
        f = Frame.model_validate_json(ws.receive_text())
    assert f.contacts and f.eval is not None


def test_contact_ids_are_not_reused_after_a_source_switch(client):
    before = {c["id"] for c in wait_for_contacts(client)}
    assert client.post("/source", json=dict(kind="simulator")).status_code == 200
    end = time.time() + 30
    after: set = set()
    while time.time() < end and not (len(after) >= 3 and after.isdisjoint(before)):
        time.sleep(0.3)                     # wait for the new session's own contacts
        after = {c["id"] for c in client.get("/contacts").json()}
    assert len(after) >= 3 and before.isdisjoint(after)
    assert min(after) > max(before)         # numbering continued, never restarted
