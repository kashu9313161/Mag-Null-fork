import { describe, expect, it } from "vitest";
import {
  bandLabel,
  burstsOf,
  channelOccupancy,
  contactColor,
  fingerprint,
  intervalHistogram,
  PALETTE,
  sortContacts,
} from "./contactViews";
import type { Burst, ContactSnapshot } from "./types";

const b = (t: number, f: number, id: string, bw = 1e6, dur = 5e-4, snr = 20): Burst => ({
  start_s: t, end_s: t + dur, freq_hz: f, bandwidth_hz: bw, snr_db: snr, peak_power_db: -40, contact_id: id,
});

describe("contact views from one burst table", () => {
  const table = [b(0, 2.402e9, "C-0001"), b(0.0075, 2.41e9, "C-0001"), b(0.015, 2.402e9, "C-0001"),
    b(0.001, 2.43e9, "C-0002", 6e6, 1.4e-4), b(0.0225, 2.41e9, "C-0001")];

  it("selects one contact's bursts", () => {
    expect(burstsOf(table, "C-0001")).toHaveLength(4);
    expect(burstsOf(table, null)).toHaveLength(0);
  });

  it("clusters channels with half the median bandwidth", () => {
    const occ = channelOccupancy(burstsOf(table, "C-0001"));
    expect(occ.map((c) => c.count)).toEqual([2, 2]);
    expect(occ[0].centre_hz).toBeCloseTo(2.402e9);
  });

  it("histograms hop intervals", () => {
    const h = intervalHistogram(burstsOf(table, "C-0001"), 3);
    expect(h.reduce((s, x) => s + x.count, 0)).toBe(3);
    expect(h[2].count).toBe(3); // all gaps equal 7.5 ms -> top bin
  });

  it("fingerprints every burst with its contact", () => {
    const fp = fingerprint(table);
    expect(fp).toHaveLength(5);
    expect(fp[3]).toEqual({ id: "C-0002", bw_hz: 6e6, dur_s: expect.closeTo(1.4e-4, 9) });
  });
});

describe("labels, colours and sorting", () => {
  it("gives a stable colour-blind-safe colour per contact", () => {
    expect(contactColor("C-0003")).toBe(contactColor("C-0003"));
    expect(PALETTE).toContain(contactColor("C-0003"));
    expect(contactColor(null)).not.toBe(contactColor("C-0001"));
  });

  it("labels bands by absolute RF or offset", () => {
    expect(bandLabel(2.4409e9, true)).toBe("2.4 GHz · 2440.9 MHz");
    expect(bandLabel(-3e6, false)).toBe("Δ -3.00 MHz");
  });

  it("sorts contacts by burst count", () => {
    const c = (id: string, n: number) => ({ id, n_bursts: n, state: "CONFIRMED" } as unknown as ContactSnapshot);
    expect(sortContacts([c("A", 3), c("B", 9)], "bursts", false).map((x) => x.id)).toEqual(["B", "A"]);
  });
});
