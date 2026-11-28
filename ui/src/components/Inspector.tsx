import { memo } from "react";
import { bandLabel, contactColor, STATE_GLYPH, STATE_TEXT } from "../contactViews";
import type { ContactSnapshot, EvalMatch } from "../types";
import { RiskPanel, WorkflowPanel } from "./OpsPanels";

// Operator-facing wording for fields the pipeline cannot fill yet. The backend's
// own reason is kept as the tooltip.
const UNAVAILABLE_TEXT: Record<string, string> = {
  classification: "needs ML — P8",
  location: "needs multi-sensor geolocation — P9",
  risk: "needs risk scoring — P7",
  operator: "needs operator workflow — P7",
  serial_number: "not available — passive signal analysis",
};

const ms = (s: number | null) => (s == null ? "—" : `${(s * 1e3).toFixed(2)} ms`);
const khz = (hz: number | null) => (hz == null ? "—" : `${(hz / 1e3).toFixed(0)} kHz`);

interface Props {
  contact: ContactSnapshot | null;
  active: boolean;
  tuned: boolean;
  evalMatch: EvalMatch | null;
  evalAvailable: boolean;
  showEval: boolean;
  onToggleEval: (on: boolean) => void;
  readOnly?: boolean;
  /** Called after an operator action so the caller can re-fetch the detail. */
  onActed?: () => void;
}

/** Selected-contact inspector: state, timing, RF evidence, hop profile, every
 *  unavailable field with its reason, and (simulator only) the evaluation overlay. */
export const Inspector = memo(function Inspector({ contact: c, active, tuned, evalMatch, evalAvailable, showEval, onToggleEval,
  readOnly = false, onActed }: Props) {
  if (!c) {
    return (
      <div className="inspector">
        <h2>Inspector</h2>
        <p className="empty">Select a contact in the rail.</p>
      </div>
    );
  }
  const hp = c.hop_profile;
  return (
    <div className="inspector">
      <h2>
        <i className="chip" style={{ background: contactColor(c.id) }} />
        {c.id}
      </h2>
      {!active && !readOnly && <p className="warn">No longer active — last snapshot shown.</p>}
      <dl className="kv">
        <dt>State</dt>
        <dd>{STATE_GLYPH[c.state]} {STATE_TEXT[c.state] ?? c.state} <span className="muted">({c.state})</span></dd>
        <dt>Waveform</dt>
        <dd>{c.waveform_type.replace("_", " ")} <span className="muted">— {c.waveform_reason}</span></dd>
        <dt>Confidence</dt>
        <dd className="muted" title="classification">needs ML — P8</dd>
        <dt>First / last heard</dt>
        <dd>{c.first_heard_s.toFixed(3)} s / {c.last_heard_s.toFixed(3)} s</dd>
        <dt>Bursts</dt>
        <dd>{c.n_bursts} total, {c.rf.recent_burst_count} recent</dd>
      </dl>

      <h3>RF evidence</h3>
      <dl className="kv">
        <dt>Centre</dt>
        <dd>{bandLabel(c.rf.centre_hz, tuned)}</dd>
        <dt>Span</dt>
        <dd>{(c.rf.span_hz / 1e6).toFixed(2)} MHz</dd>
        <dt>Bandwidth</dt>
        <dd>{khz(c.rf.median_bandwidth_hz)} median (99 % power)</dd>
        <dt>SNR</dt>
        <dd>
          {c.rf.snr_now_db.toFixed(1)} now · {c.rf.snr_median_db.toFixed(1)} median ·{" "}
          {c.rf.snr_peak_db.toFixed(1)} peak dB
        </dd>
      </dl>

      <h3>Hop profile</h3>
      {hp.insufficient_evidence ? (
        <p className="insufficient">
          Insufficient evidence — {hp.n_bursts} of {hp.min_bursts} bursts needed.
        </p>
      ) : (
        <dl className="kv">
          <dt>Hop interval</dt>
          <dd>{ms(hp.hop_interval_s)} ± {ms(hp.jitter_s)} jitter</dd>
          <dt>Dwell</dt>
          <dd>{ms(hp.dwell_s)}</dd>
          <dt>Duty cycle</dt>
          <dd>{hp.duty_cycle == null ? "—" : `${(hp.duty_cycle * 100).toFixed(0)} %`}</dd>
          <dt>Channels</dt>
          <dd>{hp.active_channels ?? "—"} active</dd>
          <dt>Stability</dt>
          <dd>{hp.stability == null ? "—" : hp.stability.toFixed(2)}</dd>
          <dt>Method</dt>
          <dd className="muted">{hp.method ?? "—"}</dd>
        </dl>
      )}

      <h3>Risk <span className="muted">(transparent, illustrative weights)</span></h3>
      <RiskPanel contact={c} />

      <h3>Workflow</h3>
      <WorkflowPanel contact={c} readOnly={readOnly} onActed={onActed} />

      <h3>Not available</h3>
      <ul className="unavail">
        {Object.entries(c.unavailable).map(([k, why]) => (
          <li key={k} title={why}>
            <strong>{k.replace("_", " ")}</strong>: {UNAVAILABLE_TEXT[k] ?? why}
          </li>
        ))}
      </ul>

      {evalAvailable && (
        <div className="eval">
          <label>
            <input type="checkbox" checked={showEval} onChange={(e) => onToggleEval(e.target.checked)} />
            Evaluation overlay (simulator only)
          </label>
          {showEval && (
            <>
              <p className="tag tag-amber eval-tag">SIMULATION TRUTH — NOT RF GEOLOCATION</p>
              {evalMatch && evalMatch.truth_emitter_id ? (
                <table className="eval-table">
                  <thead>
                    <tr><th /><th>measured</th><th>true</th></tr>
                  </thead>
                  <tbody>
                    <tr><td>Emitter</td><td>{c.id}</td><td>{evalMatch.truth_emitter_id} ({evalMatch.truth_kind})</td></tr>
                    <tr><td>Hop interval</td><td>{ms(evalMatch.measured_hop_interval_s)}</td><td>{ms(evalMatch.true_hop_interval_s)}</td></tr>
                    <tr><td>Bandwidth</td><td>{khz(evalMatch.measured_bandwidth_hz)}</td><td>{khz(evalMatch.true_bandwidth_hz)}</td></tr>
                    <tr><td>Centre</td><td>{bandLabel(evalMatch.measured_centre_hz, tuned)}</td>
                      <td>{evalMatch.true_centre_hz == null ? "—" : bandLabel(evalMatch.true_centre_hz, tuned)}</td></tr>
                    <tr><td>Purity</td><td colSpan={2}>{evalMatch.purity == null ? "—" : `${(evalMatch.purity * 100).toFixed(0)} %`}
                      {" "}of labelled bursts from that emitter</td></tr>
                  </tbody>
                </table>
              ) : (
                <p className="muted">No truth emitter matched to {c.id} yet.</p>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
});
