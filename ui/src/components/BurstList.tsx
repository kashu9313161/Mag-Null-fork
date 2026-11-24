import type { Burst } from "../types";

/** Most recent detected bursts, newest first. Times are stream signal time. */
export function BurstList({ bursts }: { bursts: Burst[] }) {
  if (!bursts.length) return <p className="empty">Waiting for detections…</p>;
  return (
    <table className="bursts">
      <thead>
        <tr>
          <th>t (s)</th>
          <th>f (MHz)</th>
          <th>BW (kHz)</th>
          <th>dur (ms)</th>
          <th>SNR (dB)</th>
        </tr>
      </thead>
      <tbody>
        {bursts.map((b) => (
          <tr key={`${b.start_s}-${b.freq_hz}`}>
            <td>{b.start_s.toFixed(4)}</td>
            <td>{(b.freq_hz / 1e6).toFixed(2)}</td>
            <td>{(b.bandwidth_hz / 1e3).toFixed(0)}</td>
            <td>{((b.end_s - b.start_s) * 1e3).toFixed(2)}</td>
            <td>{b.snr_db.toFixed(1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
