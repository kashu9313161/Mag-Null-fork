import { useCallback, useEffect, useState } from "react";
import type { ContactDetail } from "./types";

/** Full detail (risk terms, workflow history, power series) for the SELECTED
 *  contact only, from GET /contacts/{id}, refreshed at most once a second.
 *  Frames carry just the summaries (UI perf fix). `refresh()` re-fetches now,
 *  e.g. right after an operator action. */
export function useContactDetail(id: string | null, active: boolean) {
  const [detail, setDetail] = useState<ContactDetail | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!id || !active) {
      setDetail(null);
      return;
    }
    let stop = false;
    const load = () =>
      fetch(`/contacts/${encodeURIComponent(id)}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => !stop && setDetail(d))
        .catch(() => undefined);
    load();
    const timer = window.setInterval(load, 1000);
    return () => {
      stop = true;
      window.clearInterval(timer);
    };
  }, [id, active, tick]);

  const refresh = useCallback(() => setTick((t) => t + 1), []);
  return { detail: detail && detail.contact.id === id ? detail : null, refresh };
}
