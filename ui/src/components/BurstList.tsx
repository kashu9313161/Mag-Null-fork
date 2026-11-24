import type { Burst } from "../types";

/** Most recent detected bursts, newest first. Times are stream signal time.
 *  Frequencies arrive as absolute RF (useLive adds the tuning); with `tuned`
 *  false (simulator) they are offsets from the band centre. */
export function BurstList({ bursts, tuned = false }: { bursts: Burst[]; tuned?: boolean }) {
  if (!bursts.length) return <p className="empty">Waiting for detections…</p>;
  return (
    <table className="bursts">
      <thead>
        <tr>
          <th>t (s)</th>
          <th>{tuned ? "f (MHz)" : "Δf (MHz)"}</th>
          <th>BW (kHz)</th>
          <th>dur (ms)</th>
          <th>SNR (dB)</th>
        </tr>
      </thead>
      <tbody>
        {bursts.map((b) => (
          <tr key={`${b.start_s}-${b.freq_hz}`}>
            <td>{b.start_s.toFixed(4)}</td>
            <td>{(b.freq_hz / 1e6).toFixed(tuned ? 4 : 2)}</td>
            <td>{(b.bandwidth_hz / 1e3).toFixed(tuned ? 1 : 0)}</td>
            <td>{((b.end_s - b.start_s) * 1e3).toFixed(2)}</td>
            <td>{b.snr_db.toFixed(1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
