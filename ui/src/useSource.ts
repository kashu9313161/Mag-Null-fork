import { useCallback, useEffect, useState } from "react";
import type { Coverage, CoverageInputs, SourceSpec, SourceStatus } from "./types";

async function send<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data as T;
}

export const BACKEND_HINT =
  "Backend not reachable on 127.0.0.1:8765. Start it from the repo root: " +
  "uvicorn magnull.api.app:app --port 8765";

/** The Vite dev proxy answers 500/502/504 when nothing is serving on 8765. */
function httpError(status: number): string {
  return [500, 502, 503, 504].includes(status) ? `${BACKEND_HINT} (HTTP ${status})` : `GET /source: HTTP ${status}`;
}

/** Polls GET /source while `active`, and exposes the receiving controls:
 *  select a source, set centre frequency, set gain. Nothing here transmits. */
export function useSource(active: boolean) {
  const [status, setStatus] = useState<SourceStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    const poll = () =>
      fetch("/source")
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(httpError(r.status)))))
        .then((s: SourceStatus) => !stopped && setStatus(s))
        .catch((e: Error) => !stopped && setError(e.message));
    poll();
    const id = window.setInterval(poll, 1500);
    return () => {
      stopped = true;
      window.clearInterval(id);
    };
  }, [active]);

  const run = useCallback(async (url: string, body: unknown) => {
    setBusy(true);
    setError(null);
    try {
      setStatus(await send<SourceStatus>(url, body));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  return {
    status,
    busy,
    error,
    select: (spec: SourceSpec) => run("/source", spec),
    tune: (centre_freq_hz: number) => run("/source/tune", { centre_freq_hz }),
    setGain: (gain_db: number | null) =>
      run("/source/tune", gain_db === null ? { auto_gain: true } : { gain_db }),
  };
}

export const DEFAULT_COVERAGE_INPUTS: CoverageInputs = {
  // Mirrors the ILLUSTRATIVE defaults in magnull/geo/propagation.py LinkBudget.
  emitter_eirp_dbm: 14,
  emitter_bandwidth_hz: 125e3,
  noise_figure_db: 6,
  required_snr_db: 10,
};

/** Fetches GET /coverage for the current inputs and tuned frequency. */
export function useCoverage(active: boolean, inputs: CoverageInputs, freqHz: number | undefined) {
  const [coverage, setCoverage] = useState<Coverage | null>(null);
  useEffect(() => {
    if (!active) return;
    const params = new URLSearchParams(
      Object.entries(inputs).map(([k, v]) => [k, String(v)]),
    );
    if (freqHz) params.set("freq_hz", String(freqHz));
    const ctl = new AbortController();
    const id = window.setTimeout(() => {
      fetch(`/coverage?${params}`, { signal: ctl.signal })
        .then((r) => (r.ok ? r.json() : null))
        .then((c) => c && setCoverage(c))
        .catch(() => undefined);
    }, 250); // debounce typing
    return () => {
      window.clearTimeout(id);
      ctl.abort();
    };
  }, [active, inputs, freqHz]);
  return active ? coverage : null;
}
