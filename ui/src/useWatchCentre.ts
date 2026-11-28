import { useEffect, useMemo, useState } from "react";
import type { Site } from "./types";

/** Where the Live RF "6 km watch area" is centred, and why. */
export interface WatchCentre {
  lat: number;
  lon: number;
  source: "browser" | "site";
  /** Browser-reported accuracy (m) when source is "browser". */
  accuracy_m: number | null;
  /** Why the site is used instead of the browser location, if it is. */
  reason: string | null;
}

/** While `active`, ask the browser for the current location once. If the user
 *  allows it, centre on it; otherwise fall back to the configured sensor site.
 *  The browser shows its own permission prompt; nothing is sent to the backend. */
export function useWatchCentre(active: boolean, site: Site | null): WatchCentre | null {
  const [geo, setGeo] = useState<{ lat: number; lon: number; accuracy_m: number } | null>(null);
  const [reason, setReason] = useState<string | null>(null);

  useEffect(() => {
    if (!active || geo) return;
    if (!("geolocation" in navigator)) {
      setReason("browser geolocation not available");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (p) => setGeo({ lat: p.coords.latitude, lon: p.coords.longitude, accuracy_m: p.coords.accuracy }),
      (e) => setReason(e.code === e.PERMISSION_DENIED ? "location permission denied" : `location unavailable (${e.message})`),
      { enableHighAccuracy: false, timeout: 10_000, maximumAge: 300_000 },
    );
  }, [active, geo]);

  // Memoised so the same centre is the same object (the globe is memoised on it).
  return useMemo<WatchCentre | null>(() => {
    if (geo) return { ...geo, source: "browser", reason: null };
    if (!site) return null;
    return { lat: site.lat, lon: site.lon, source: "site", accuracy_m: null,
      reason: reason ?? "waiting for location permission" };
  }, [geo, site?.lat, site?.lon, reason]);
}
