"""P7 operator layer: risk, rules, allowlist, workflow, storage, evidence, API."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig
from magnull.api.schemas import Site
from magnull.ops.evidence import EvidenceRecorder, IqRing, sha256_file
from magnull.ops.risk import WEIGHTS, risk_score
from magnull.ops.rules import SWARM_MIN_CONTACTS, Fingerprint, RuleState, apply_rules
from magnull.ops.store import Store
from magnull.ops.workflow import ContactWorkflow, WorkflowError

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


def snap(cid="C-0001", state="CONFIRMED", wtype="narrowband_hopper", centre=5e6, bw=500e3,
         hop=5e-3, stability=0.9, snr=20.0, power=None, first=0.0, last=5.0):
    return dict(
        id=cid, state=state, waveform_type=wtype, first_heard_s=first, last_heard_s=last,
        rf=dict(centre_hz=centre, span_hz=4e6, median_bandwidth_hz=bw, snr_median_db=snr,
                power_series=power or []),
        hop_profile=dict(insufficient_evidence=False, hop_interval_s=hop, stability=stability),
        unavailable={"risk": "P7", "operator": "P7", "classification": "needs ML"})


# ---------------------------------------------------------------- risk

def test_risk_is_a_transparent_weighted_sum():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    r = risk_score(snap())
    assert r["score"] == pytest.approx(sum(t["contribution"] for t in r["terms"]), abs=0.2)
    assert {t["name"] for t in r["terms"]} == set(WEIGHTS)
    assert all(t["reason"] for t in r["terms"])


def test_risk_terms_respond_to_measurements():
    base = risk_score(snap(wtype="swept_interferer"))["score"]
    assert risk_score(snap())["score"] > base                          # drone-like waveform
    rising = [[t, -60 + 10 * t] for t in np.linspace(0, 2, 10)]
    assert risk_score(snap(power=rising))["score"] > risk_score(snap())["score"]
    assert risk_score(snap(), in_swarm=True)["score"] > risk_score(snap())["score"]
    assert risk_score(snap(), allowlisted=True)["score"] == 0


# ---------------------------------------------------------------- rules

def test_swarm_raises_one_grouped_alert_and_again_only_when_it_grows():
    st = RuleState()
    group = [snap(f"C-000{i}") for i in range(1, SWARM_MIN_CONTACTS + 1)]
    a1 = apply_rules(st, group, 1.0, set())
    assert [a["type"] for a in a1] == ["swarm"] and len(a1[0]["members"]) == SWARM_MIN_CONTACTS
    assert apply_rules(st, group, 1.1, set()) == []                    # same group: no repeat
    a3 = apply_rules(st, group + [snap("C-0009")], 1.2, set())
    assert a3[0]["type"] == "swarm" and "C-0009" in a3[0]["members"]
    assert apply_rules(RuleState(), group[:-1], 1.0, set()) == []      # below threshold
    assert apply_rules(RuleState(), group, 1.0, {"C-0001"}) == []      # allowlisted don't count


def test_rf_silence_after_rising_power_is_a_labelled_heuristic():
    st = RuleState()
    rising = [[t, -60 + 10 * t] for t in np.linspace(0, 2, 10)]
    apply_rules(st, [snap(power=rising)], 2.0, set())
    alerts = apply_rules(st, [snap(state="QUIET", power=rising)], 2.5, set())
    assert alerts[0]["type"] == "rf_silence_after_rise" and "HEURISTIC" in alerts[0]["reason"]
    assert apply_rules(st, [snap(state="QUIET", power=rising)], 2.6, set()) == []   # once
    flat = RuleState()
    apply_rules(flat, [snap(power=[[t, -60] for t in range(10)])], 1, set())
    assert apply_rules(flat, [snap(state="QUIET")], 2, set()) == []


def test_fingerprint_matches_band_hop_and_bandwidth():
    fp = Fingerprint.from_snapshot(snap(), "my own controller")
    assert fp.matches(snap(centre=5.5e6))
    assert not fp.matches(snap(centre=40e6))           # other band
    assert not fp.matches(snap(hop=8e-3))              # other hop interval
    assert not fp.matches(snap(bw=1.5e6))              # other bandwidth


# ---------------------------------------------------------------- workflow

def test_workflow_follows_the_cisa_tiers_and_logs_every_action():
    wf = ContactWorkflow("C-0001")
    with pytest.raises(WorkflowError):
        wf.apply("close", 0.0)                         # cannot skip steps
    wf.apply("acknowledge", 1.0, "seen")
    with pytest.raises(WorkflowError):
        wf.apply("classify", 2.0, classification="hostile")   # not an allowed class
    wf.apply("classify", 2.0, classification="suspicious")
    wf.apply("dispose", 3.0, "logged and watching", disposition="suspicious-monitor")
    wf.apply("note", 3.5, "still active")
    wf.apply("close", 4.0)
    assert wf.state == "CLOSED"
    assert [h["action"] for h in wf.history] == ["acknowledge", "classify", "dispose", "note", "close"]
    assert wf.history[2]["disposition"] == "suspicious-monitor" and wf.history[0]["wall_time"] == 1.0


# ---------------------------------------------------------------- storage

def test_store_history_and_export(tmp_path):
    st = Store(tmp_path / "m.db")
    sid = st.new_session("simulator", "test", 20e6, 0.0)
    s1 = snap(last=1.0)
    st.record_frame(sid, 1.0, [s1], [dict(contact_id="C-0001", start_s=0.9, end_s=0.95, freq_hz=5e6,
                                          bandwidth_hz=5e5, snr_db=20, peak_power_db=-40)],
                    [dict(t_s=1.0, contact_id="C-0001", type="new_confirmed", severity="warning",
                          reason="x", suppressed=False)], ["C-0001"])
    st.record_frame(sid, 9.0, [snap(last=9.0)], [], [], ["C-0001"])
    at1 = st.history_at(sid, 1.5)
    assert [c["last_heard_s"] for c in at1["contacts"]] == [1.0] and len(at1["bursts"]) == 1
    assert st.history_at(sid, 8.0)["contacts"] == []            # not heard within 5 s of t=8
    assert st.history_range(sid)["t1_s"] == 9.0
    text, media = st.export("bursts", "csv", sid)
    assert media == "text/csv" and text.splitlines()[0].startswith("session,contact_id")
    assert json.loads(st.export("alerts", "json")[0])[0]["type"] == "new_confirmed"
    with pytest.raises(ValueError):
        st.export("sqlite_master", "csv")
    st.close()


# ---------------------------------------------------------------- evidence

def test_ring_keeps_a_byte_budget_and_extracts_windows():
    ring = IqRing(1e6, budget_bytes=8 * 30_000)
    for k in range(10):
        ring.push(k * 0.01, np.full(10_000, k, np.complex64))
    t0, t1 = ring.span
    assert ring.bytes <= ring.budget and t0 == pytest.approx(0.07) and t1 == pytest.approx(0.10)
    start, x = ring.extract(0.085, 0.095)
    assert start == pytest.approx(0.085) and len(x) == 10_000 and set(x.real) == {8.0, 9.0}


def test_evidence_written_as_sigmf_with_a_verifiable_sha256(tmp_path):
    rec = EvidenceRecorder(tmp_path / "ev", half_window_s=0.002)
    rec.reset(1e6, 2.44e9)
    rng = np.random.default_rng(0)
    assert rec.request(0.015, "C-0001", "new_confirmed", "test")
    assert not rec.request(0.016, "C-0001", "new_confirmed", "again")    # rate-limited
    out = []
    for k in range(4):
        out += rec.push(k * 0.01, (rng.standard_normal(10_000) + 0j).astype(np.complex64), session=1)
    assert len(out) == 1
    meta = json.loads(Path(out[0]["meta_path"]).read_text())
    assert meta["global"]["core:datatype"] == "ci16_le"
    assert meta["global"]["magnull:sha256"] == out[0]["sha256"] == sha256_file(Path(out[0]["data_path"]))
    assert out[0]["n_samples"] == 4000 and meta["captures"][0]["core:frequency"] == 2.44e9


# ---------------------------------------------------------------- API end to end

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=tmp_path))) as c:
        c.tmp = tmp_path
        yield c


def wait_for(fn, timeout=40.0):
    end = time.time() + timeout
    while time.time() < end:
        got = fn()
        if got:
            return got
        time.sleep(0.3)
    return None


def test_live_frames_carry_risk_and_workflow_and_persist(client):
    with client.websocket_connect("/ws/live") as ws:
        for _ in range(60):
            f = json.loads(ws.receive_text())
            if f["contacts"]:
                break
    c = f["contacts"][0]
    # Frames carry summaries (score, workflow state); the heavy detail is REST-only.
    assert c["risk"]["score"] is not None and c["risk"]["terms"] == []
    assert c["operator"]["state"] == "NEW" and c["operator"]["history"] == []
    assert c["rf"]["power_series"] == [] and c["hop_profile"]["channel_occupancy"] is None
    assert "risk" not in c["unavailable"] and "operator" not in c["unavailable"]
    full = wait_for(lambda: (r := client.get(f"/contacts/{c['id']}")).status_code == 200 and r.json())
    assert full and full["contact"]["risk"]["terms"]
    assert wait_for(lambda: client.get("/history/range").json()["n_snapshots"])
    rng = client.get("/history/range").json()
    assert client.get("/history/at", params={"t_s": rng["t1_s"]}).json()["contacts"]


def test_workflow_and_allowlist_via_api(client):
    cid = wait_for(lambda: [c["id"] for c in client.get("/contacts").json()])[0]
    assert client.post(f"/contacts/{cid}/action", json=dict(action="close")).status_code == 409
    r = client.post(f"/contacts/{cid}/action", json=dict(action="acknowledge", note="on it"))
    assert r.status_code == 200 and r.json()["workflow"]["state"] == "ACKNOWLEDGED"
    assert client.get("/actions", params={"contact_id": cid}).json()[0]["note"] == "on it"
    fp = client.post(f"/contacts/{cid}/allowlist", json=dict(label="test entry")).json()
    assert fp["label"] == "test entry" and client.get("/allowlist").json()
    flagged = wait_for(lambda: [c for c in client.get("/contacts").json()
                                if c["id"] == cid and c["operator"]["allowlisted"]])
    assert flagged and flagged[0]["risk"]["score"] == 0


def test_alerts_save_sigmf_evidence(client):
    ev = wait_for(lambda: client.get("/evidence").json(), timeout=60)
    assert ev, "the demo scene raises new_confirmed alerts, which should save evidence"
    e = ev[0]
    assert Path(e["data_path"]).is_file() and sha256_file(Path(e["data_path"])) == e["sha256"]
    assert client.get("/export/evidence.csv").status_code == 200


def test_evidence_files_keep_the_alert_time_in_their_name(tmp_path):
    rec = EvidenceRecorder(tmp_path / "ev", half_window_s=0.001, min_gap_s=0.0)
    rec.reset(1e6, 0.0)
    rec.request(0.0123, "C-0001", "new_confirmed", "a")
    rec.request(0.0124, "C-0001", "new_confirmed", "b")      # same second, different time
    out = []
    for k in range(4):
        out += rec.push(k * 0.01, np.ones(10_000, np.complex64), session=1)
    names = {Path(o["data_path"]).name for o in out}
    assert len(names) == 2 and any("t0p012" in n for n in names)
