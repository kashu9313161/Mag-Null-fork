"""API tests: REST endpoints, WebSocket frame schema, live-session behaviour."""

import math

import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig, LiveSession, compute_block
from magnull.api.schemas import Frame, Site
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(LiveConfig(site=DELHI))) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_config_reports_site_and_receiver(client):
    cfg = client.get("/config").json()
    assert cfg["site"] == {"lat": 28.6139, "lon": 77.2090, "alt_m": 216.0}
    assert cfg["sample_rate_hz"] == 20e6 and cfg["fft_size"] == 1024
    assert cfg["source"] == "simulator" and cfg["centre_freq_hz"] == 0.0
    # Display bins span the band: last bin centre = first + (n - 1) * step, inside +/- fs/2.
    last = cfg["freq_start_hz"] + (cfg["display_bins"] - 1) * cfg["freq_step_hz"]
    assert -10e6 < cfg["freq_start_hz"] < last < 10e6


def test_websocket_streams_valid_frames(client):
    with client.websocket_connect("/ws/live") as ws:
        frames = [Frame.model_validate_json(ws.receive_text()) for _ in range(3)]
    for f in frames:
        assert len(f.spectrum_db) == 256 and len(f.noise_floor_db) == 256
        assert f.sim_truth_tracks                        # simulator source only
        assert all(t.position.provenance == "simulated_truth" for t in f.sim_truth_tracks)
        assert f.eval is not None
    assert frames[0].seq < frames[1].seq < frames[2].seq
    assert frames[0].t_s < frames[1].t_s < frames[2].t_s


def test_frames_carry_no_simulator_truth_except_the_labelled_fields():
    raw = Frame.model_fields.keys()
    truth_like = {k for k in raw if "truth" in k or k == "eval"}
    assert truth_like == {"sim_truth_tracks", "eval"}
    for k in truth_like:
        assert "SIMULATOR ONLY" in Frame.model_fields[k].description


def test_block_detects_bursts_and_assigns_each_to_one_frame():
    cfg = LiveConfig(site=DELHI)
    frames = compute_block(cfg, SimulatorSource(seed=0), 0)
    assert len(frames) == 20                     # simulator: 50 ms block in 20 frames
    bursts = [(b.start_s, b.freq_hz) for f in frames for b in f["bursts"]]
    assert len(bursts) >= 5                      # 50 ms holds ~10 + ~16 hops and an oven burst
    starts = [s for s, _ in bursts]
    assert starts == sorted(starts)              # frames are in time order
    assert len(set(bursts)) == len(bursts)       # no burst sent twice (emitters may share a start)


def test_session_keeps_stream_time_continuous_across_blocks():
    cfg = LiveConfig(site=DELHI)
    session = LiveSession(cfg, SimulatorSource(seed=0))
    try:
        times = [session.next_frame(0.0).t_s for _ in range(45)]  # crosses two block edges
    finally:
        session.close()
    steps = [b - a for a, b in zip(times, times[1:])]
    assert all(s > 0 for s in steps)
    assert max(steps) == pytest.approx(session.timing.signal_s_per_frame, rel=0.1)


def test_demo_truth_trajectories_stay_near_the_sensor():
    scene = demo_scene()
    limits = {"hopper-A": 1500, "hopper-B": 2500, "oven": 700}
    for label, traj in scene.trajectories.items():
        for t in range(0, 600, 7):
            lat, lon, alt = traj.position(float(t), DELHI.lat, DELHI.lon, DELHI.alt_m)
            north = math.radians(lat - DELHI.lat) * 6_371_000
            east = math.radians(lon - DELHI.lon) * 6_371_000 * math.cos(math.radians(DELHI.lat))
            assert math.hypot(north, east) <= limits[label] * 1.01
            assert alt > DELHI.alt_m
