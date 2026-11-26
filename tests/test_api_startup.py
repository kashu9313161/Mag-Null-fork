"""Regression: the console showed "Reconnecting" and "GET /source: HTTP 500".

Cause: the backend had been started as `uvicorn magnull.api:app --reload`. That
target does not exist, so the reloader held port 8765 while its worker failed to
import, and the Vite proxy answered every request with 500. The API code itself
was fine. Guarded here: the documented target loads, the app starts on the
simulator, and a startup -> replay -> simulator round trip keeps serving. The UI
now names the cause ("Backend not reachable ... start it with ...").
"""

from dataclasses import replace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from uvicorn.importer import import_from_string

from magnull.api.app import create_app
from magnull.api.live import LiveConfig
from magnull.api.schemas import Frame, Site
from magnull.sources.recordings import TAMPERE_MAMBO_CONTROL, write_sigmf_meta
from magnull.sources.replay import write_ci16

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


def test_documented_uvicorn_target_loads_the_app():
    assert isinstance(import_from_string("magnull.api.app:app"), FastAPI)


def test_starts_on_simulator_and_survives_replay_round_trip(tmp_path):
    rec = TAMPERE_MAMBO_CONTROL
    rec.data_path(tmp_path).parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    noise = 0.05 * (rng.standard_normal(2_400_000) + 1j * rng.standard_normal(2_400_000))
    write_ci16(rec.data_path(tmp_path), noise.astype(np.complex64))   # 20 ms stand-in
    write_sigmf_meta(replace(rec), tmp_path)

    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=tmp_path))) as c:
        assert c.get("/source").json()["kind"] == "simulator"           # default source
        for spec, kind in ((dict(kind="replay", recording=rec.id), "replay"),
                           (dict(kind="simulator", scene="5"), "simulator")):
            r = c.post("/source", json=spec)
            assert r.status_code == 200 and r.json()["kind"] == kind
            assert c.get("/source").status_code == 200
            assert c.get("/config").status_code == 200
        with c.websocket_connect("/ws/live") as ws:
            frame = Frame.model_validate_json(ws.receive_text())
    assert len(frame.spectrum_db) == 256
