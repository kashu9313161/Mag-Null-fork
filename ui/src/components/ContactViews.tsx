import { memo, useMemo } from "react";
import {
  burstsOf,
  channelOccupancy,
  contactColor,
  fingerprint,
  hopPattern,
  intervalHistogram,
  snrTimeline,
} from "../contactViews";
import type { Burst } from "../types";
import { MiniPlot } from "./MiniPlot";

const mhz = (hz: number) => (hz / 1e6).toFixed(1);
const msFmt = (s: number) => `${(s * 1e3).toFixed(1)}ms`;

/** Per-contact RF views, all computed from the one rolling burst table. */
export const ContactViews = memo(function ContactViews({ table, selected }: { table: Burst[]; selected: string | null }) {
  const mine = useMemo(() => burstsOf(table, selected), [table, selected]);
  const color = contactColor(selected);
  const hop = useMemo(() => hopPattern(mine).map(([x, y]) => ({ x, y, color, selected: true })), [mine, color]);
  const occ = useMemo(() => channelOccupancy(mine), [mine]);
  const occBars = useMemo(() => {
    if (!occ.length) return [];
    const w = occ.length > 1 ? Math.min(...occ.slice(1).map((c, i) => c.centre_hz - occ[i].centre_hz)) * 0.4 : 5e5;
    return occ.map((c) => ({ x0: c.centre_hz - w, x1: c.centre_hz + w, y: c.count }));
  }, [occ]);
  const gaps = useMemo(() => intervalHistogram(mine).map((b) => ({ x0: b.lo, x1: b.hi, y: b.count })), [mine]);
  const snr = useMemo(() => snrTimeline(mine).map(([x, y]) => ({ x, y, color, selected: true })), [mine, color]);
  const fp = useMemo(
    () => fingerprint(table.slice(-1500)).map((p) => ({ x: p.dur_s, y: p.bw_hz, color: contactColor(p.id), selected: p.id === selected })),
    [table, selected],
  );
  const empty = selected ? "Waiting for this contact's bursts" : "Select a contact";

  return (
    <div className="views">
      <figure>
        <figcaption>Hop pattern — frequency vs time</figcaption>
        <MiniPlot dots={hop} xLabel="time (s)" yLabel="MHz" fmtX={(v) => v.toFixed(2)} fmtY={mhz} empty={empty} />
      </figure>
      <figure>
        <figcaption>Channel occupancy — bursts per channel</figcaption>
        <MiniPlot bars={occBars} barColor={color} xLabel="channel (MHz)" yLabel="bursts" fmtX={mhz} fmtY={(v) => v.toFixed(0)} empty={empty} />
      </figure>
      <figure>
        <figcaption>Hop interval — gaps between burst starts</figcaption>
        <MiniPlot bars={gaps} barColor={color} xLabel="gap" yLabel="count" fmtX={msFmt} fmtY={(v) => v.toFixed(0)} empty={empty} />
      </figure>
      <figure>
        <figcaption>SNR timeline</figcaption>
        <MiniPlot dots={snr} xLabel="time (s)" yLabel="dB" fmtX={(v) => v.toFixed(2)} fmtY={(v) => v.toFixed(0)} empty={empty} />
      </figure>
      <figure className="wide">
        <figcaption>Fingerprint — bandwidth vs duration, all contacts (selected: large, white ring)</figcaption>
        <MiniPlot dots={fp} xLabel="duration (log)" yLabel="bandwidth (log)" logX logY fmtX={msFmt}
          fmtY={(v) => `${(v / 1e3).toFixed(0)}kHz`} empty="No bursts yet" />
      </figure>
    </div>
  );
});
