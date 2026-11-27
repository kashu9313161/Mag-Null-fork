// Per-contact views, all derived from ONE rolling burst table (useLive `table`).
// Pure functions so they can be unit-tested without a browser.
import type { Burst, ContactSnapshot } from "./types";

/** Okabe-Ito colour-blind-safe palette (black omitted: the background is dark). */
export const PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"];

/** Stable colour per contact ID (from its number), so a contact keeps its colour. */
export function contactColor(id: string | null | undefined): string {
  if (!id) return "#6b6860";
  const n = parseInt(id.replace(/\D/g, ""), 10);
  return PALETTE[(Number.isFinite(n) ? n : 0) % PALETTE.length];
}

export function burstsOf(table: Burst[], id: string | null): Burst[] {
  return id ? table.filter((b) => b.contact_id === id) : [];
}

/** Hop pattern: one dot per burst, [start time s, frequency Hz]. */
export function hopPattern(bursts: Burst[]): [number, number][] {
  return bursts.map((b) => [b.start_s, b.freq_hz]);
}

function median(xs: number[]): number {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Channel occupancy: centre frequencies clustered with tolerance = half the
 *  median bandwidth (the backend's rule), with a burst count per channel. */
export function channelOccupancy(bursts: Burst[]): { centre_hz: number; count: number }[] {
  if (!bursts.length) return [];
  const tol = 0.5 * median(bursts.map((b) => b.bandwidth_hz));
  const f = bursts.map((b) => b.freq_hz).sort((a, b) => a - b);
  const groups: number[][] = [[f[0]]];
  for (let i = 1; i < f.length; i++) {
    if (f[i] - f[i - 1] > tol) groups.push([]);
    groups[groups.length - 1].push(f[i]);
  }
  return groups.map((g) => ({ centre_hz: g.reduce((a, b) => a + b, 0) / g.length, count: g.length }));
}

/** Histogram of gaps between consecutive burst starts (s). */
export function intervalHistogram(bursts: Burst[], nBins = 24): { lo: number; hi: number; count: number }[] {
  const starts = bursts.map((b) => b.start_s).sort((a, b) => a - b);
  const gaps = starts.slice(1).map((t, i) => t - starts[i]).filter((g) => g > 0);
  if (!gaps.length) return [];
  const max = Math.max(...gaps);
  const w = max / nBins || 1e-6;
  const bins = Array.from({ length: nBins }, (_, k) => ({ lo: k * w, hi: (k + 1) * w, count: 0 }));
  for (const g of gaps) bins[Math.min(nBins - 1, Math.floor(g / w))].count += 1;
  return bins;
}

/** SNR timeline: [start time s, SNR dB]. */
export function snrTimeline(bursts: Burst[]): [number, number][] {
  return bursts.map((b) => [b.start_s, b.snr_db]);
}

/** Fingerprint scatter over ALL contacts: bandwidth vs duration per burst. */
export function fingerprint(table: Burst[]): { id: string | null; bw_hz: number; dur_s: number }[] {
  return table.map((b) => ({ id: b.contact_id ?? null, bw_hz: b.bandwidth_hz, dur_s: b.end_s - b.start_s }));
}

/** Short band label. Absolute RF when tuned (centre > 0), else an offset. */
export function bandLabel(hz: number, tuned: boolean): string {
  if (!tuned) return `Δ ${(hz / 1e6).toFixed(2)} MHz`;
  if (hz >= 2.4e9 && hz <= 2.4835e9) return `2.4 GHz · ${(hz / 1e6).toFixed(1)} MHz`;
  if (hz >= 5.725e9 && hz <= 5.875e9) return `5.8 GHz · ${(hz / 1e6).toFixed(1)} MHz`;
  return `${(hz / 1e6).toFixed(3)} MHz`;
}

/** Compact band for the rail: absolute MHz when tuned, else the offset. */
export function bandShort(hz: number, tuned: boolean): string {
  return tuned ? `${(hz / 1e6).toFixed(1)} MHz` : `Δ${(hz / 1e6).toFixed(2)} MHz`;
}

/** Operator-facing state names (standard tracking terms internally). */
export const STATE_TEXT: Record<string, string> = {
  TENTATIVE: "Acquiring",
  CONFIRMED: "Tracking",
  QUIET: "Quiet",
  LOST: "Lost",
};

/** Text glyph per state, so state never depends on colour alone. */
export const STATE_GLYPH: Record<string, string> = { TENTATIVE: "◌", CONFIRMED: "●", QUIET: "◐", LOST: "○" };

export type SortKey = "id" | "state" | "waveform" | "band" | "last" | "bursts" | "risk";

const STATE_ORDER: Record<string, number> = { CONFIRMED: 0, QUIET: 1, TENTATIVE: 2, LOST: 3 };

export function sortContacts(list: ContactSnapshot[], key: SortKey, asc: boolean): ContactSnapshot[] {
  const val = (c: ContactSnapshot): number | string => {
    switch (key) {
      case "id": return c.id;
      case "state": return STATE_ORDER[c.state] ?? 9;
      case "waveform": return c.waveform_type;
      case "band": return c.rf.centre_hz;
      case "last": return c.last_heard_s;
      case "bursts": return c.n_bursts;
      case "risk": return c.risk?.score ?? -1;
    }
  };
  const out = [...list].sort((a, b) => {
    const x = val(a), y = val(b);
    return x < y ? -1 : x > y ? 1 : 0;
  });
  return asc ? out : out.reverse();
}
