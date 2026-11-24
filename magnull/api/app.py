"""FastAPI app: REST /health and /config, WebSocket /ws/live.

One background task produces frames at `frame_rate_hz` and fans them out to
every connected client through a small per-client queue. A slow client drops
its oldest frames instead of slowing everyone else down.

Run:  uvicorn magnull.api.app:app --reload --port 8765
"""

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from magnull.api.live import LiveConfig, LiveSession
from magnull.api.schemas import Config, Frame


class Broadcaster:
    """Runs the live session on a fixed tick and copies each frame to all clients."""

    def __init__(self, session: LiveSession, rate_hz: float):
        self.session = session
        self.period = 1.0 / rate_hz
        self.clients: set[asyncio.Queue] = set()
        self.frames_sent = 0

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=5)
        self.clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    async def run(self) -> None:
        start = time.monotonic()
        next_tick = start
        while True:
            frame: Frame = await asyncio.to_thread(self.session.next_frame,
                                                   time.monotonic() - start)
            for q in self.clients:
                if q.full():
                    q.get_nowait()              # drop the oldest frame for slow clients
                q.put_nowait(frame)
            self.frames_sent += 1
            next_tick += self.period
            await asyncio.sleep(max(0.0, next_tick - time.monotonic()))


def create_app(cfg: LiveConfig | None = None) -> FastAPI:
    cfg = cfg or LiveConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        session = LiveSession(cfg)
        app.state.broadcaster = Broadcaster(session, cfg.frame_rate_hz)
        task = asyncio.create_task(app.state.broadcaster.run())
        try:
            yield
        finally:
            task.cancel()
            session.close()

    app = FastAPI(title="MAG_NULL", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        b: Broadcaster = app.state.broadcaster
        return {"status": "ok", "frames_produced": b.frames_sent, "clients": len(b.clients)}

    @app.get("/config", response_model=Config)
    def config() -> Config:
        return cfg.public()

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        await ws.accept()
        b: Broadcaster = app.state.broadcaster
        q = b.subscribe()
        try:
            while True:
                frame: Frame = await q.get()
                await ws.send_text(frame.model_dump_json())
        except WebSocketDisconnect:
            pass
        finally:
            b.unsubscribe(q)

    return app


app = create_app()
