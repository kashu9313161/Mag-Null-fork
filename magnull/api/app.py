"""FastAPI app: REST /health, /config, /source, /coverage; WebSocket /ws/live.

One background task produces frames at `frame_rate_hz` and fans them out to
every connected client through a small per-client queue. A slow client drops
its oldest frames instead of slowing everyone else down.

The source (simulator, RTL-SDR or a replay file) can be switched at runtime
with POST /source. If a source cannot be opened, or fails while running (dongle
unplugged), the error is reported in GET /source and the stream falls back to
the simulator rather than crashing. Everything here is RECEIVE ONLY.

Run:  uvicorn magnull.api.app:app --reload --port 8765
"""

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from magnull.api.live import LiveConfig, LiveSession, open_source
from magnull.api.schemas import (Alert, Config, ContactDetail, ContactSnapshot, Frame,
                                 SourceSpec, SourceStatus, TuneRequest)
from magnull.ops.service import Operations
from magnull.ops.workflow import CLASSIFICATIONS, DISPOSITIONS, WorkflowError
from magnull.tracking.contacts import IdAllocator
from magnull.geo.propagation import LinkBudget, coverage_estimate
from magnull.sources.base import SourceError, SourceUnavailable
from magnull.sources.recordings import RECORDINGS, Recording
from magnull.sources.rtlsdr_source import PRESETS

RATIO_WINDOW_S = 5.0


class Broadcaster:
    """Runs the live session on a fixed tick and copies each frame to all clients."""

    def __init__(self, cfg: LiveConfig, session: LiveSession):
        self.cfg = cfg
        self.session = session
        self.period = 1.0 / cfg.frame_rate_hz
        self.clients: set[asyncio.Queue] = set()
        self.frames_sent = 0
        self.last_error: str | None = None
        self.latest: Frame | None = None      # last frame sent (for GET /contacts)
        self._lock = asyncio.Lock()           # one session swap or frame at a time
        self._history: deque[tuple[float, float]] = deque()   # (wall time, stream t_s)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=5)
        self.clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    @property
    def time_ratio(self) -> float | None:
        """Signal seconds streamed per wall second over the last RATIO_WINDOW_S.

        1.0 = real time. The simulator shows ~0.025 (40x slow motion). An RTL-SDR
        below 1.0 means the pipeline could not keep up and blocks were dropped.
        """
        h = self._history
        if len(h) < 5 or h[-1][0] - h[0][0] < 1.0:
            return None
        return round((h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]), 4)

    async def replace(self, session: LiveSession) -> None:
        """Swap in a new session; close the old one off the event loop."""
        async with self._lock:
            old, self.session = self.session, session
            self._history.clear()
        await asyncio.to_thread(old.close)

    async def _fallback(self, error: Exception) -> None:
        self.last_error = f"{type(error).__name__}: {error} -- fell back to the simulator"
        sim = await asyncio.to_thread(
            lambda: LiveSession(self.cfg, open_source(SourceSpec(kind="simulator"), self.cfg),
                                ops=self.session.pipeline.ops,
                                config_id=self.session.config_id + 1,
                                ids=self.session.pipeline.tracker.ids))
        await self.replace(sim)

    async def run(self) -> None:
        start = time.monotonic()
        next_tick = start
        while True:
            try:
                async with self._lock:
                    session = self.session
                    frame: Frame = await asyncio.to_thread(session.next_frame,
                                                           time.monotonic() - start)
            except SourceError as e:
                await self._fallback(e)
                next_tick = time.monotonic()
                continue
            now = time.monotonic()
            self._history.append((now, frame.t_s))
            while self._history and now - self._history[0][0] > RATIO_WINDOW_S:
                self._history.popleft()
            # Serialise ONCE per frame, off the event loop; every client gets the same
            # text (it used to be re-serialised per client, on the loop).
            text = await asyncio.to_thread(frame.model_dump_json)
            for q in self.clients:
                if q.full():
                    q.get_nowait()              # drop the oldest frame for slow clients
                q.put_nowait(text)
            self.frames_sent += 1
            self.latest = frame
            next_tick = max(next_tick + self.period, now - self.period)   # no burst catch-up
            await asyncio.sleep(max(0.0, next_tick - time.monotonic()))

    def status(self) -> SourceStatus:
        src = self.session.source
        lim = src.limits
        return SourceStatus(
            kind=src.kind, description=src.describe(), realtime=src.realtime,
            sample_rate_hz=src.sample_rate_hz, centre_freq_hz=src.centre_freq_hz,
            gain_db=src.gain_db, tunable=lim is not None,
            min_freq_hz=lim.min_freq_hz if lim else None,
            max_freq_hz=lim.max_freq_hz if lim else None,
            gains_db=list(lim.gains_db) if lim else [], limits_note=lim.note if lim else "",
            time_ratio=self.time_ratio, dropped_blocks=self.session.dropped_blocks,
            last_error=self.last_error, presets=PRESETS,
            scene=getattr(src, "scene", None),
            recording=recording_info(getattr(src, "recording", None), self.cfg.data_dir),
            recordings=[recording_info(r, self.cfg.data_dir) for r in RECORDINGS.values()])


def recording_info(rec: Recording | None, data_dir) -> dict | None:
    """What the console shows for a public recording, including its CC BY citation."""
    if rec is None:
        return None
    return dict(id=rec.id, title=rec.title, description=rec.description,
                citation=rec.citation, licence=rec.licence, licence_url=rec.licence_url,
                doi=rec.doi, url=f"https://doi.org/{rec.doi}",
                sample_rate_hz=rec.sample_rate_hz, centre_freq_hz=rec.centre_freq_hz,
                size_bytes=rec.size_bytes, available=rec.data_path(data_dir).is_file())


def start_session(cfg: LiveConfig, spec: SourceSpec, config_id: int,
                  ids: IdAllocator | None = None, ops: Operations | None = None) -> LiveSession:
    return LiveSession(cfg, open_source(spec, cfg), config_id=config_id, ids=ids, ops=ops)


class ActionRequest(BaseModel):
    """One operator workflow action (see magnull/ops/workflow.py)."""
    action: str
    note: str = ""
    classification: str | None = None
    disposition: str | None = None


class AllowlistRequest(BaseModel):
    label: str = ""


def create_app(cfg: LiveConfig | None = None) -> FastAPI:
    cfg = cfg or LiveConfig.from_env()
    ids = IdAllocator()          # contact IDs are never reused, even across source switches

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        error = None
        ops = app.state.ops = Operations(cfg.data_dir)
        try:
            session = start_session(cfg, cfg.startup, 0, ids, ops)
        except SourceError as e:              # e.g. MAGNULL_SOURCE=rtlsdr, no dongle
            error = f"{e} -- started with the simulator instead"
            session = start_session(cfg, SourceSpec(kind="simulator"), 0, ids, ops)
        app.state.broadcaster = Broadcaster(cfg, session)
        app.state.broadcaster.last_error = error
        task = asyncio.create_task(app.state.broadcaster.run())
        try:
            yield
        finally:
            task.cancel()
            app.state.broadcaster.session.close()
            ops.close()

    app = FastAPI(title="MAG_NULL", lifespan=lifespan)

    def broadcaster() -> Broadcaster:
        return app.state.broadcaster

    @app.get("/health")
    def health() -> dict:
        b = broadcaster()
        return {"status": "ok", "frames_produced": b.frames_sent, "clients": len(b.clients),
                "source": b.session.source.kind, "last_error": b.last_error}

    @app.get("/config", response_model=Config)
    def config() -> Config:
        b = broadcaster()
        return b.session.public_config(b.time_ratio)

    @app.get("/recordings")
    def recordings() -> list[dict]:
        """Registered public recordings, their citations, and whether each is downloaded."""
        return [recording_info(r, cfg.data_dir) for r in RECORDINGS.values()]

    @app.get("/source", response_model=SourceStatus)
    def source_status() -> SourceStatus:
        return broadcaster().status()

    @app.post("/source", response_model=SourceStatus)
    async def select_source(spec: SourceSpec) -> SourceStatus:
        """Switch the IQ source. 503 if it cannot be opened (the old one keeps running)."""
        b = broadcaster()
        if b.session.source.kind == "rtlsdr" and spec.kind == "rtlsdr":
            # The dongle is single-user: release it before reopening with new settings.
            await b.replace(start_session(cfg, SourceSpec(kind="simulator"),
                                          b.session.config_id + 1, ids, app.state.ops))
        try:
            session = await asyncio.to_thread(start_session, cfg, spec, b.session.config_id + 1,
                                              ids, app.state.ops)
        except SourceUnavailable as e:
            b.last_error = str(e)
            raise HTTPException(503, detail=str(e)) from e
        except SourceError as e:
            b.last_error = str(e)
            raise HTTPException(422, detail=str(e)) from e
        b.last_error = None
        await b.replace(session)
        return b.status()

    @app.post("/source/tune", response_model=SourceStatus)
    def tune(req: TuneRequest) -> SourceStatus:
        """Set centre frequency and/or gain on a tunable (RTL-SDR) source."""
        b = broadcaster()
        src = b.session.source
        if src.limits is None:
            raise HTTPException(409, detail=f"{src.kind} source is not tunable")
        try:
            if req.centre_freq_hz is not None:
                src.tune(req.centre_freq_hz)
            if req.auto_gain:
                src.set_gain(None)
            elif req.gain_db is not None:
                src.set_gain(req.gain_db)
        except SourceError as e:
            raise HTTPException(422, detail=str(e)) from e
        return b.status()

    @app.get("/coverage")
    def coverage(
        freq_hz: float | None = Query(None, gt=0, description="Default: tuned frequency, "
                                      "or 868 MHz for the simulator"),
        emitter_eirp_dbm: float = Query(LinkBudget.emitter_eirp_dbm),
        emitter_bandwidth_hz: float = Query(LinkBudget.emitter_bandwidth_hz, gt=0),
        emitter_height_m: float = Query(LinkBudget.emitter_height_m, ge=0),
        rx_antenna_gain_dbi: float = Query(LinkBudget.rx_antenna_gain_dbi),
        rx_height_m: float = Query(LinkBudget.rx_height_m, ge=0),
        noise_figure_db: float = Query(LinkBudget.noise_figure_db, ge=0),
        required_snr_db: float = Query(LinkBudget.required_snr_db),
        misc_losses_db: float = Query(LinkBudget.misc_losses_db, ge=0),
        reference_m: float = Query(6000.0, gt=0),
    ) -> dict:
        """Free-space detection-range ESTIMATE around the sensor for an ASSUMED emitter.

        No terrain, buildings or foliage; all defaults illustrative. Not an emitter
        map: a single receiver cannot locate transmitters (that is Phase 7).
        """
        b = broadcaster()
        if freq_hz is None:
            freq_hz = b.session.source.centre_freq_hz or LinkBudget.freq_hz
        budget = LinkBudget(freq_hz=freq_hz, emitter_eirp_dbm=emitter_eirp_dbm,
                            emitter_bandwidth_hz=emitter_bandwidth_hz,
                            emitter_height_m=emitter_height_m,
                            rx_antenna_gain_dbi=rx_antenna_gain_dbi, rx_height_m=rx_height_m,
                            noise_figure_db=noise_figure_db, required_snr_db=required_snr_db,
                            misc_losses_db=misc_losses_db)
        return {"site": cfg.site.model_dump(), **coverage_estimate(budget, reference_m)}

    @app.get("/contacts", response_model=list[ContactSnapshot])
    def contacts(include_tentative: bool = False) -> list[ContactSnapshot]:
        """Contacts as of the last frame sent (TENTATIVE ones only on request)."""
        frame = broadcaster().latest
        if frame is None:
            return []
        return [c for c in frame.contacts if include_tentative or c.state != "TENTATIVE"]

    @app.get("/contacts/{contact_id}", response_model=ContactDetail)
    def contact(contact_id: str) -> dict:
        """One contact with its last 30 s of bursts, channel and hop-interval
        histograms and power series (active or recently LOST contacts)."""
        detail = broadcaster().session.pipeline.contact_detail(contact_id)
        if detail is None:
            raise HTTPException(404, detail=f"no contact {contact_id} in the current session")
        return detail

    @app.get("/alerts", response_model=list[Alert])
    def alerts(limit: int = Query(50, ge=1, le=200)) -> list[dict]:
        """Most recent alerts first."""
        recent = list(broadcaster().session.pipeline.tracker.alerts)[-limit:]
        return [vars(a) for a in reversed(recent)]

    # ---------------------------------------------------------------- P7 operator layer
    @app.post("/contacts/{contact_id}/action")
    def contact_action(contact_id: str, req: ActionRequest) -> dict:
        """Apply a workflow action (acknowledge, classify, dispose, close, reopen, note).
        Every action is logged with a timestamp. 409 if not allowed in the current state."""
        try:
            return app.state.ops.act(contact_id, req.action, req.note, req.classification,
                                     req.disposition)
        except WorkflowError as e:
            raise HTTPException(409, detail=str(e)) from e

    @app.get("/workflow/options")
    def workflow_options() -> dict:
        return dict(classifications=CLASSIFICATIONS, dispositions=DISPOSITIONS)

    @app.get("/actions")
    def actions(contact_id: str | None = None) -> list[dict]:
        return app.state.ops.store.actions(contact_id)

    @app.get("/allowlist")
    def allowlist() -> list[dict]:
        return app.state.ops.store.allowlist()

    @app.post("/contacts/{contact_id}/allowlist")
    def allowlist_contact(contact_id: str, req: AllowlistRequest) -> dict:
        """Allowlist a contact by its current RF fingerprint (band, hop interval, bandwidth)."""
        try:
            return app.state.ops.allowlist_contact(contact_id, req.label)
        except KeyError as e:
            raise HTTPException(404, detail=f"no snapshot for {contact_id} yet") from e

    @app.delete("/allowlist/{entry_id}")
    def remove_allowlist(entry_id: int) -> dict:
        app.state.ops.remove_allowlist(entry_id)
        return {"removed": entry_id}

    @app.get("/evidence")
    def evidence(session: int | None = None) -> list[dict]:
        """Saved SigMF evidence files with their SHA-256 hashes."""
        return app.state.ops.store.evidence(session)

    @app.get("/history/sessions")
    def history_sessions() -> list[dict]:
        return app.state.ops.store.sessions()

    @app.get("/history/range")
    def history_range(session: int | None = None) -> dict:
        return app.state.ops.store.history_range(session or app.state.ops.session)

    @app.get("/history/at")
    def history_at(t_s: float, session: int | None = None) -> dict:
        """The stored picture at stream time t: contacts, recent bursts, alerts."""
        return app.state.ops.store.history_at(session or app.state.ops.session, t_s)

    @app.get("/export/{table}.{fmt}")
    def export(table: str, fmt: str, session: int | None = None) -> Response:
        try:
            text, media = app.state.ops.store.export(table, fmt, session)
        except ValueError as e:
            raise HTTPException(400, detail=str(e)) from e
        return Response(text, media_type=media,
                        headers={"Content-Disposition": f'attachment; filename="magnull_{table}.{fmt}"'})

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        await ws.accept()
        b = broadcaster()
        q = b.subscribe()
        try:
            while True:
                await ws.send_text(await q.get())
        except WebSocketDisconnect:
            pass
        finally:
            b.unsubscribe(q)

    return app


app = create_app()
