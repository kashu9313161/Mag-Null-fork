"""API with switchable sources: replay, RTL-SDR (fake driver), fallback, coverage.

No hardware: the RTL-SDR is replaced by a fake pyrtlsdr object, and real-RF
behaviour is exercised with a .cu8 replay file written from the simulator.
"""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig, LiveSession, timing_for
from magnull.api.schemas import Frame, Site, SourceSpec
from magnull.sources import rtlsdr_source
from magnull.sources.replay import FileReplaySource, write_cu8
from magnull.sources.simulator import hopping_signal

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)
FS = 2.4e6


@pytest.fixture
def data_dir(tmp_path):
    """A data/ folder holding 0.5 s of illustrative hops recorded as .cu8."""
    iq, _truth = hopping_signal(FS, 0.5, hop_interval_s=5e-3,
                                channels_hz=(-600e3, -200e3, 300e3, 700e3), snr_db=20,
                                symbol_rate=50e3, deviation_hz=12.5e3, seed=7)
    write_cu8(tmp_path / "hops.cu8", iq / (4 * np.std(iq)))
    return tmp_path


class FakeRtlSdr:
    valid_gains_db = [0.0, 19.7, 29.7, 49.6]

    def __init__(self, device_index=0):
        self.sample_rate = self.center_freq = 0.0
        self.gain = None
        self.unplugged = False
        self.rng = np.random.default_rng(0)

    def read_bytes(self, n):
        if self.unplugged:
            raise OSError("LIBUSB_ERROR_NO_DEVICE")
        time.sleep(n / 2 / self.sample_rate * 0.05)          # 20x faster than real hardware
        return self.rng.integers(100, 156, n, dtype=np.uint8).tobytes()

    def close(self):
        pass


@pytest.fixture
def client(data_dir, monkeypatch):
    devices = []

    def driver():
        class Tracked(FakeRtlSdr):
            def __init__(self, i=0):
                super().__init__(i)
                devices.append(self)
        return Tracked, lambda: 1

    monkeypatch.setattr(rtlsdr_source, "_load_driver", driver)
    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=data_dir))) as c:
        c.devices = devices
        yield c


def wait_for(client, kind, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get("/source").json()
        if st["kind"] == kind:
            return st
        time.sleep(0.1)
    raise AssertionError(f"source never became {kind}: {st}")


def test_source_status_defaults_to_simulator(client):
    st = client.get("/source").json()
    assert st["kind"] == "simulator" and not st["tunable"] and not st["realtime"]
    assert st["last_error"] is None
    assert {p["name"] for p in st["presets"]} >= {"433 MHz ISM", "868 MHz SRD", "915 MHz ISM"}


def test_switch_to_replay_streams_real_time_frames_without_sim_truth(client):
    r = client.post("/source", json=dict(kind="replay", path="hops.cu8", sample_rate_hz=FS,
                                         centre_freq_hz=433.92e6))
    assert r.status_code == 200, r.text
    cfg = client.get("/config").json()
    assert cfg["source"] == "replay" and cfg["centre_freq_hz"] == 433.92e6
    assert cfg["signal_s_per_frame"] == pytest.approx(0.1)       # 100 ms per 100 ms frame
    with client.websocket_connect("/ws/live") as ws:
        frames = [Frame.model_validate_json(ws.receive_text()) for _ in range(12)]
    frames = [f for f in frames if f.config_id == cfg["config_id"]]
    assert frames, "no frames from the replay session"
    assert all(f.sim_truth_tracks is None and f.eval is None for f in frames)  # real RF: no truth
    assert all(f.centre_freq_hz == 433.92e6 for f in frames)
    assert sum(len(f.bursts) for f in frames) > 0


def test_replay_path_must_stay_inside_data_dir(client):
    r = client.post("/source", json=dict(kind="replay", path="../../etc/passwd"))
    assert r.status_code == 503 and "inside" in r.json()["detail"]
    assert client.get("/source").json()["kind"] == "simulator"   # old source kept running


def test_rtlsdr_select_tune_and_gain(client):
    r = client.post("/source", json=dict(kind="rtlsdr", centre_freq_hz=868e6, gain_db=30))
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["kind"] == "rtlsdr" and st["realtime"] and st["tunable"]
    assert st["gain_db"] == 29.7 and st["centre_freq_hz"] == 868e6
    assert st["min_freq_hz"] < 433e6 and st["max_freq_hz"] < 2.4e9   # 2.4 GHz out of reach

    st = client.post("/source/tune", json=dict(centre_freq_hz=915e6, auto_gain=True)).json()
    assert st["centre_freq_hz"] == 915e6 and st["gain_db"] is None
    assert client.post("/source/tune", json=dict(centre_freq_hz=5.8e9)).status_code == 422


def test_rtlsdr_missing_device_returns_503_and_keeps_simulator(client, monkeypatch):
    monkeypatch.setattr(rtlsdr_source, "_load_driver", lambda: (FakeRtlSdr, lambda: 0))
    r = client.post("/source", json=dict(kind="rtlsdr"))
    assert r.status_code == 503 and "No RTL-SDR found" in r.json()["detail"]
    st = client.get("/source").json()
    assert st["kind"] == "simulator" and "No RTL-SDR found" in st["last_error"]


def test_unplugged_dongle_falls_back_to_simulator(client):
    assert client.post("/source", json=dict(kind="rtlsdr")).status_code == 200
    client.devices[-1].unplugged = True
    st = wait_for(client, "simulator")
    assert "unplugged" in st["last_error"] and "fell back" in st["last_error"]


def test_tune_on_simulator_is_rejected(client):
    assert client.post("/source/tune", json=dict(centre_freq_hz=433e6)).status_code == 409


def test_coverage_defaults_and_scaling(client):
    est = client.get("/coverage", params=dict(freq_hz=868e6)).json()
    assert est["site"]["lat"] == DELHI.lat
    assert est["reference_m"] == 6000
    assert est["free_space_range_m"] == pytest.approx(31_500, rel=0.01)  # see test_propagation
    louder = client.get("/coverage", params=dict(freq_hz=868e6, emitter_eirp_dbm=20.0206)).json()
    assert louder["free_space_range_m"] == pytest.approx(2 * est["free_space_range_m"], rel=1e-3)
    assert "illustrative" in est["assumptions"]


def test_coverage_follows_the_tuned_frequency(client):
    client.post("/source", json=dict(kind="rtlsdr", centre_freq_hz=433.92e6))
    assert client.get("/coverage").json()["inputs"]["freq_hz"] == 433.92e6


def test_time_ratio_is_measured(client):
    client.post("/source", json=dict(kind="replay", path="hops.cu8", sample_rate_hz=FS))
    end = time.time() + 10
    ratio = None
    while ratio is None and time.time() < end:
        time.sleep(0.3)
        ratio = client.get("/config").json()["time_ratio"]
    assert ratio is not None and 0.2 < ratio <= 1.2              # real-time pacing, measured


def test_replay_session_timing_is_real_time(data_dir):
    src = FileReplaySource(data_dir / "hops.cu8", FS)
    t = timing_for(src)
    assert t.block_s == pytest.approx(0.5) and t.signal_s_per_frame == pytest.approx(0.1)
    session = LiveSession(LiveConfig(site=DELHI, data_dir=data_dir), src)
    try:
        f = session.next_frame(0.0)
    finally:
        session.close()
    assert f.sim_truth_tracks is None and f.eval is None and f.centre_freq_hz == 0.0


def test_startup_falls_back_when_rtlsdr_is_missing(monkeypatch, data_dir):
    monkeypatch.setattr(rtlsdr_source, "_load_driver", lambda: (FakeRtlSdr, lambda: 0))
    cfg = LiveConfig(site=DELHI, data_dir=data_dir, startup=SourceSpec(kind="rtlsdr"))
    with TestClient(create_app(cfg)) as c:
        st = c.get("/source").json()
    assert st["kind"] == "simulator" and "No RTL-SDR found" in st["last_error"]
