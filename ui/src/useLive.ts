import { useEffect, useState } from "react";
import type { Burst, Config, Frame, LinkStatus } from "./types";

const MAX_BURSTS = 40;

/** Connects to /ws/live (via the Vite proxy), reconnecting with backoff,
 *  and fetches /config once the link is up. */
export function useLive() {
  const [config, setConfig] = useState<Config | null>(null);
  const [status, setStatus] = useState<LinkStatus>("connecting");
  const [frame, setFrame] = useState<Frame | null>(null);
  const [bursts, setBursts] = useState<Burst[]>([]);
  const [fps, setFps] = useState(0);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | undefined;
    let attempts = 0;
    let stopped = false;
    const arrivals: number[] = [];

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/live`);
      ws.onopen = () => {
        attempts = 0;
        setStatus("live");
        fetch("/config")
          .then((r) => r.json())
          .then(setConfig)
          .catch(() => undefined);
      };
      ws.onmessage = (event) => {
        const f: Frame = JSON.parse(event.data);
        const now = performance.now();
        arrivals.push(now);
        while (arrivals.length && now - arrivals[0] > 2000) arrivals.shift();
        setFps(arrivals.length / 2);
        setFrame(f);
        if (f.bursts.length) {
          setBursts((prev) => [...f.bursts.slice().reverse(), ...prev].slice(0, MAX_BURSTS));
        }
      };
      ws.onclose = () => {
        if (stopped) return;
        setStatus("reconnecting");
        setFps(0);
        attempts += 1;
        timer = window.setTimeout(connect, Math.min(5000, 500 * 2 ** attempts));
      };
    };

    connect();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      ws?.close();
    };
  }, []);

  return { config, status, frame, bursts, fps };
}
