import { useEffect, useRef } from "react";
import { useCanvasSize } from "./canvas";

export interface Dot {
  x: number;
  y: number;
  color: string;
  /** Selected points are drawn larger, with a white ring (never colour alone). */
  selected?: boolean;
}
export interface Bar {
  x0: number;
  x1: number;
  y: number;
}

interface Props {
  dots?: Dot[];
  bars?: Bar[];
  barColor?: string;
  xLabel: string;
  yLabel: string;
  fmtX?: (v: number) => string;
  fmtY?: (v: number) => string;
  logX?: boolean;
  logY?: boolean;
  empty?: string;
}

/** Small canvas plot: scatter dots and/or histogram bars with min/max axis ticks. */
export function MiniPlot({ dots = [], bars = [], barColor = "#56B4E9", xLabel, yLabel,
  fmtX = (v) => v.toPrecision(3), fmtY = (v) => v.toPrecision(3), logX = false, logY = false,
  empty = "No data yet" }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useCanvasSize(ref);

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const { w, h } = size;
    ctx.clearRect(0, 0, w, h);
    ctx.font = "10px 'IBM Plex Mono', ui-monospace, monospace";
    ctx.fillStyle = "#7d7a72";
    if (!dots.length && !bars.length) {
      ctx.fillText(empty, 8, h / 2);
      return;
    }
    const tx = (v: number) => (logX ? Math.log10(Math.max(v, 1e-12)) : v);
    const ty = (v: number) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
    const xs = [...dots.map((d) => tx(d.x)), ...bars.flatMap((b) => [tx(b.x0), tx(b.x1)])];
    const ys = [...dots.map((d) => ty(d.y)), ...bars.map((b) => ty(b.y)), ...(bars.length ? [0] : [])];
    let [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    if (x1 - x0 < 1e-12) { x0 -= 0.5; x1 += 0.5; }
    if (y1 - y0 < 1e-12) { y0 -= 0.5; y1 += 0.5; }
    const pad = { l: 8, r: 8, t: 6, b: 26 };
    const px = (v: number) => pad.l + ((v - x0) / (x1 - x0)) * (w - pad.l - pad.r);
    const py = (v: number) => h - pad.b - ((v - y0) / (y1 - y0)) * (h - pad.t - pad.b);

    ctx.strokeStyle = "#2a2925";
    ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
    ctx.fillStyle = barColor;
    for (const b of bars) {
      const left = px(tx(b.x0)), right = px(tx(b.x1));
      ctx.fillRect(left + 0.5, py(ty(b.y)), Math.max(1, right - left - 1), py(y0) - py(ty(b.y)));
    }
    for (const d of [...dots].sort((a, b) => Number(!!a.selected) - Number(!!b.selected))) {
      ctx.beginPath();
      ctx.arc(px(tx(d.x)), py(ty(d.y)), d.selected ? 3.5 : 2, 0, 2 * Math.PI);
      ctx.fillStyle = d.color;
      ctx.globalAlpha = d.selected ? 1 : 0.45;
      ctx.fill();
      if (d.selected) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    ctx.fillStyle = "#7d7a72";
    const inv = (v: number, log: boolean) => (log ? 10 ** v : v);
    ctx.fillText(fmtX(inv(x0, logX)), pad.l, h - 14);
    const right = fmtX(inv(x1, logX));
    ctx.fillText(right, w - pad.r - ctx.measureText(right).width, h - 14);
    ctx.fillText(`${xLabel}`, w / 2 - ctx.measureText(xLabel).width / 2, h - 3);
    ctx.fillText(`${yLabel} ${fmtY(inv(y1, logY))}`, pad.l + 3, pad.t + 10);
  }, [dots, bars, size, barColor, xLabel, yLabel, fmtX, fmtY, logX, logY, empty]);

  return <canvas ref={ref} className="miniplot" />;
}
