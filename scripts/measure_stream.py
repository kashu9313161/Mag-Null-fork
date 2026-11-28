"""Measure what the console receives and whether the backend event loop stays free.

    python -m scripts.measure_stream                       # simulator, 15 s
    python -m scripts.measure_stream --source tampere      # Tampere replay preset
    python -m scripts.measure_stream --url http://127.0.0.1:8765 --seconds 20

Connects to a RUNNING backend. Reports:
  * WebSocket frames/s and frame size (mean / p95 KB), and which fields make up
    the bytes (contacts, spectrum, bursts, eval, truth tracks, ...)
  * event-loop responsiveness: latency of GET /health polled every 100 ms while
    the stream runs. FastAPI answers /health on the event loop, so if DSP or
    storage ever ran on the loop, these latencies would jump to the block time.
Numbers depend on the machine; rerun before and after a change.
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx
import websockets


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


async def run(url: str, seconds: float) -> dict:
    ws_url = url.replace("http", "ws", 1) + "/ws/live"
    sizes, fields, arrivals, health = [], {}, [], []
    stop = time.monotonic() + seconds

    async def poll():
        async with httpx.AsyncClient(timeout=5) as c:
            while time.monotonic() < stop:
                t = time.perf_counter()
                await c.get(url + "/health")
                health.append((time.perf_counter() - t) * 1e3)
                await asyncio.sleep(0.1)

    async def listen():
        async with websockets.connect(ws_url, max_size=None) as ws:
            while time.monotonic() < stop:
                raw = await asyncio.wait_for(ws.recv(), timeout=10)
                arrivals.append(time.monotonic())
                sizes.append(len(raw))
                for k, v in json.loads(raw).items():
                    fields[k] = fields.get(k, 0) + len(json.dumps(v, separators=(",", ":")))

    await asyncio.gather(poll(), listen())
    n = len(sizes)
    span = arrivals[-1] - arrivals[0] if n > 1 else 1
    total = sum(fields.values()) or 1
    return dict(frames=n, fps=(n - 1) / span, kb_mean=statistics.mean(sizes) / 1e3,
                kb_p95=pct(sizes, 0.95) / 1e3,
                field_share={k: round(100 * v / total, 1) for k, v in
                             sorted(fields.items(), key=lambda kv: -kv[1])},
                health_ms_p50=pct(health, 0.5), health_ms_p95=pct(health, 0.95),
                health_ms_max=max(health) if health else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--source", choices=("simulator", "tampere", "keep"), default="keep")
    args = ap.parse_args()
    if args.source != "keep":
        spec = (dict(kind="simulator", scene="5") if args.source == "simulator"
                else dict(kind="replay", recording="tampere_mambo_control_2g"))
        httpx.post(args.url + "/source", json=spec, timeout=60).raise_for_status()
        time.sleep(3)                                   # let the new session warm up
    r = asyncio.run(run(args.url, args.seconds))
    print(f"frames {r['frames']}  frames/s {r['fps']:.1f}  size mean {r['kb_mean']:.1f} KB  "
          f"p95 {r['kb_p95']:.1f} KB")
    print("bytes by field (%):", r["field_share"])
    print(f"/health latency ms: p50 {r['health_ms_p50']:.1f}  p95 {r['health_ms_p95']:.1f}  "
          f"max {r['health_ms_max']:.1f}")


if __name__ == "__main__":
    main()
