import { useEffect, useRef } from "react";
import type { Config, Frame } from "../types";

const ROWS = 240; // history kept on screen (24 s at 10 Hz)

// Colour ramp from near-black through violet and orange to warm white.
const STOPS: [number, [number, number, number]][] = [
  [0.0, [7, 7, 10]],
  [0.3, [43, 27, 74]],
  [0.6, [194, 65, 12]],
  [0.85, [245, 165, 36]],
  [1.0, [255, 247, 224]],
];
const LUT = Array.from({ length: 256 }, (_, k) => {
  const v = k / 255;
  const j = STOPS.findIndex(([s]) => s >= v);
  if (j <= 0) return STOPS[0][1];
  const [s0, c0] = STOPS[j - 1];
  const [s1, c1] = STOPS[j];
  const t = (v - s0) / (s1 - s0);
  return c0.map((c, i) => Math.round(c + t * (c1[i] - c))) as [number, number, number];
});

/** Scrolling waterfall: newest row on top, coloured by power above the noise
 *  floor (-3 to +30 dB). Cyan ticks mark where a detected burst starts. */
export function Waterfall({ config, frame }: { config: Config | null; frame: Frame | null }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !frame || !config) return;
    const bins = frame.spectrum_db.length;
    if (canvas.width !== bins) {
      canvas.width = bins;
      canvas.height = ROWS;
    }

    ctx.drawImage(canvas, 0, 1); // scroll everything down one row
    const row = ctx.createImageData(bins, 1);
    frame.spectrum_db.forEach((db, i) => {
      const v = (db - frame.noise_floor_db[i] + 3) / 33;
      const [r, g, b] = LUT[Math.round(255 * Math.min(1, Math.max(0, v)))];
      row.data.set([r, g, b, 255], i * 4);
    });
    ctx.putImageData(row, 0, 0);

    ctx.fillStyle = "#22d3ee";
    for (const b of frame.bursts) {
      const i0 = (b.freq_hz - b.bandwidth_hz / 2 - config.freq_start_hz) / config.freq_step_hz;
      const i1 = (b.freq_hz + b.bandwidth_hz / 2 - config.freq_start_hz) / config.freq_step_hz;
      ctx.fillRect(Math.floor(i0), 0, Math.max(1, Math.ceil(i1 - i0)), 1);
    }
  }, [frame, config]);

  return <canvas ref={ref} className="plot waterfall" />;
}
