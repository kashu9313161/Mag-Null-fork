import { useEffect, useState } from "react";
import type { Alert, Burst, Config, Frame, LinkStatus } from "./types";

const MAX_BURSTS = 40;
/** Rolling burst table behind every per-contact view (absolute RF, contact IDs). */
const MAX_TABLE = 4000;
const MAX_ALERTS = 60;

/** Connects to /ws/live (via the Vite proxy), reconnecting with backoff.
 *  Fetches /config when the link comes up and again whenever a frame carries a
 *  new config_id (the backend switched source: new sample rate / axes). */
export function useLive() {
  const [config, setConfig] = useState<Config | null>(null);
  const [status, setStatus] = useState<LinkStatus>("connecting");
  const [frame, setFrame] = useState<Frame | null>(null);
  const [bursts, setBursts] = useState<Burst[]>([]);
  const [fps, setFps] = useState(0);
  const [table, setTable] = useState<Burst[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | undefined;
    let attempts = 0;
    let stopped = false;
    let configId = -1; // config_id of the config we hold (or are fetching)
    const arrivals: number[] = [];

    const loadConfig = () =>
      fetch("/config")
        .then((r) => r.json())
        .then((c: Config) => {
          configId = c.config_id;
          setConfig(c);
        })
        .catch(() => undefined);

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/live`);
      ws.onopen = () => {
        attempts = 0;
        setStatus("live");
        loadConfig();
      };
      ws.onmessage = (event) => {
        const f: Frame = JSON.parse(event.data);
        const now = performance.now();
        arrivals.push(now);
        while (arrivals.length && now - arrivals[0] > 2000) arrivals.shift();
        setFps(arrivals.length / 2);
        if (f.config_id !== configId) {
          configId = f.config_id; // fetch once, not once per frame
          setBursts([]);
          setTable([]);
          loadConfig();
        }
        setFrame(f);
        if (f.bursts.length) {
          // Store absolute RF (offset + this frame's tuning) so a retune can't relabel history.
          const abs = f.bursts.map((b) => ({ ...b, freq_hz: b.freq_hz + f.centre_freq_hz }));
          setBursts((prev) => [...abs.slice().reverse(), ...prev].slice(0, MAX_BURSTS));
          setTable((prev) => [...prev, ...abs].slice(-MAX_TABLE));
        }
        if (f.alerts.length) {
          setAlerts((prev) => [...f.alerts.slice().reverse(), ...prev].slice(0, MAX_ALERTS));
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

  // Frames drawn against a config from another source would be mis-scaled.
  const matched = frame && config && frame.config_id === config.config_id ? frame : null;
  return { config, status, frame: matched, bursts, table, alerts, fps };
}
