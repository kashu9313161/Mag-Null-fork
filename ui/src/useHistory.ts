import { useEffect, useState } from "react";
import type { HistoryAt, HistoryRange } from "./types";

/** History mode: the stored stream-time range of the current session, and the
 *  picture (contacts, bursts, alerts) at the slider position, from SQLite. */
export function useHistory(active: boolean, tS: number | null) {
  const [range, setRange] = useState<HistoryRange | null>(null);
  const [at, setAt] = useState<HistoryAt | null>(null);

  useEffect(() => {
    if (!active) return;
    let stop = false;
    const load = () =>
      fetch("/history/range").then((r) => r.json()).then((d) => !stop && setRange(d)).catch(() => undefined);
    load();
    const id = window.setInterval(load, 3000);
    return () => {
      stop = true;
      window.clearInterval(id);
    };
  }, [active]);

  useEffect(() => {
    if (!active || tS == null) return;
    let stop = false;
    const timer = window.setTimeout(() => {
      fetch(`/history/at?t_s=${tS}`).then((r) => r.json()).then((d) => !stop && setAt(d)).catch(() => undefined);
    }, 150); // debounce while dragging
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [active, tS]);

  return { range, at };
}
