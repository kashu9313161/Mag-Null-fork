import { useEffect, useRef } from "react";
import type { Config, Frame } from "../types";
import { median, useCanvasSize } from "./canvas";

const SPAN_DB = 40; // vertical range shown above (floor - 5 dB)

/** Live spectrum: this frame's power (amber) over the noise floor (grey). */
export function Spectrum({ config, frame }: { config: Config | null; frame: Frame | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useCanvasSize(ref);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !frame || !config) return;
    const { w, h } = size;
    const pad = { l: 34, r: 8, t: 8, b: 20 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const lo = median(frame.noise_floor_db) - 5;
    const x = (i: number) => pad.l + (i / (frame.spectrum_db.length - 1)) * pw;
    const y = (db: number) => pad.t + ph * (1 - Math.min(1, Math.max(0, (db - lo) / SPAN_DB)));

    ctx.clearRect(0, 0, w, h);
    ctx.font = "10px 'IBM Plex Mono', ui-monospace, monospace";
    ctx.fillStyle = "#7d7a72";
    ctx.strokeStyle = "#24231f";
    ctx.lineWidth = 1;

    // Frequency grid every 2.5 MHz, power grid every 10 dB.
    const fHalf = config.sample_rate_hz / 2;
    for (let f = -fHalf; f <= fHalf + 1; f += 2.5e6) {
      const i = (f - config.freq_start_hz) / config.freq_step_hz;
      const gx = x(Math.min(Math.max(i, 0), frame.spectrum_db.length - 1));
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      if (Math.abs(f) % 5e6 < 1) ctx.fillText(`${f / 1e6}`, gx - 6, h - 6);
    }
    for (let d = 0; d <= SPAN_DB; d += 10) {
      const gy = y(lo + d);
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.fillText(`${Math.round(lo + d)}`, 2, gy + 3);
    }

    const line = (values: number[], color: string, width: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.stroke();
    };
    line(frame.noise_floor_db, "#6b6860", 1);
    line(frame.spectrum_db, "#f5a524", 1.4);
  }, [frame, config, size]);

  return <canvas ref={ref} className="plot" />;
}
