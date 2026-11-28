import { useState } from "react";
import type { ContactSnapshot } from "../types";

const CLASSES = ["friendly", "unknown", "suspicious"] as const;
// CISA's three response tiers (benign: log; suspicious: document and monitor;
// criminal activity or safety risk: report).
const DISPOSITIONS = [
  { value: "benign-log", label: "Benign — log it" },
  { value: "suspicious-monitor", label: "Suspicious — document and monitor" },
  { value: "report", label: "Criminal / safety risk — report" },
] as const;
const STEPS = ["NEW", "ACKNOWLEDGED", "CLASSIFIED", "DISPOSITION", "CLOSED"];

async function post(url: string, body: unknown): Promise<string | null> {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) });
  if (r.ok) return null;
  const d = await r.json().catch(() => ({}));
  return typeof d.detail === "string" ? d.detail : `HTTP ${r.status}`;
}

/** Risk score with every term, its weight and its reason. */
export function RiskPanel({ contact }: { contact: ContactSnapshot }) {
  const risk = contact.risk;
  if (!risk) return <p className="muted">Risk not computed for this source.</p>;
  return (
    <div className="risk">
      <p>
        <span className="risk-score">{risk.score.toFixed(0)}</span>
        <span className="muted"> / 100 — {risk.note}</span>
      </p>
      <div className="risk-bar" aria-hidden>
        <i style={{ width: `${Math.min(100, risk.score)}%` }} />
      </div>
      <table className="risk-table">
        <thead>
          <tr><th>term</th><th>value</th><th>× weight</th><th>= pts</th></tr>
        </thead>
        <tbody>
          {risk.terms.map((t) => (
            <tr key={t.name} title={t.reason}>
              <td>{t.name.replace(/_/g, " ")}<div className="muted">{t.reason}</div></td>
              <td>{t.value.toFixed(2)}</td>
              <td>{t.weight.toFixed(2)}</td>
              <td>{t.contribution.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Operator workflow: NEW -> ACKNOWLEDGED -> CLASSIFIED -> DISPOSITION -> CLOSED. */
export function WorkflowPanel({ contact, readOnly, onActed }: { contact: ContactSnapshot; readOnly: boolean;
  onActed?: () => void }) {
  const op = contact.operator;
  const [note, setNote] = useState("");
  const [cls, setCls] = useState<string>("unknown");
  const [disp, setDisp] = useState<string>("suspicious-monitor");
  const [label, setLabel] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  if (!op) return <p className="muted">Workflow not available for this source.</p>;

  const act = async (action: string, extra: Record<string, string> = {}) => {
    setBusy(true);
    setErr(await post(`/contacts/${contact.id}/action`, { action, note, ...extra }));
    setNote("");
    setBusy(false);
    onActed?.();
  };
  const allow = async () => {
    setBusy(true);
    setErr(await post(`/contacts/${contact.id}/allowlist`, { label }));
    setBusy(false);
    onActed?.();
  };
  const can = (a: string) => !readOnly && !busy && op.next_actions.includes(a);

  return (
    <div className="workflow">
      <ol className="steps">
        {STEPS.map((s) => (
          <li key={s} className={s === op.state ? "on" : ""}>{s === op.state ? "▶ " : ""}{s}</li>
        ))}
      </ol>
      <p className="muted">
        {op.classification ? `Classified: ${op.classification}. ` : ""}
        {op.disposition ? `Disposition: ${op.disposition}.` : ""}
        {op.allowlisted ? ` Allowlisted (${op.allowlist_label}): alerts suppressed.` : ""}
      </p>
      {readOnly ? (
        <p className="muted">History view: workflow is read-only.</p>
      ) : (
        <>
          <input className="note" placeholder="Note (logged with the action)" value={note}
            onChange={(e) => setNote(e.target.value)} />
          <div className="wf-buttons">
            <button disabled={!can("acknowledge")} onClick={() => act("acknowledge")}>Acknowledge</button>
            <span>
              <select value={cls} onChange={(e) => setCls(e.target.value)} disabled={!can("classify")}>
                {CLASSES.map((c) => <option key={c}>{c}</option>)}
              </select>
              <button disabled={!can("classify")} onClick={() => act("classify", { classification: cls })}>Classify</button>
            </span>
            <span>
              <select value={disp} onChange={(e) => setDisp(e.target.value)} disabled={!can("dispose")}>
                {DISPOSITIONS.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
              </select>
              <button disabled={!can("dispose")} onClick={() => act("dispose", { disposition: disp })}>Dispose</button>
            </span>
            <button disabled={!can("close")} onClick={() => act("close")}>Close</button>
            <button disabled={!can("reopen")} onClick={() => act("reopen")}>Reopen</button>
            <button disabled={!can("note") || !note} onClick={() => act("note")}>Add note</button>
          </div>
          {!op.allowlisted && (
            <div className="wf-buttons">
              <input className="note" placeholder="Allowlist label, e.g. 'our own controller'" value={label}
                onChange={(e) => setLabel(e.target.value)} />
              <button disabled={busy} onClick={allow} title="Match future contacts by band, hop interval and bandwidth">
                Allowlist this RF fingerprint
              </button>
            </div>
          )}
        </>
      )}
      {err && <p className="warn">{err}</p>}
      {op.history.length > 0 && (
        <ul className="action-log">
          {[...op.history].reverse().map((h, i) => (
            <li key={i}>
              <span className="muted">{new Date(h.wall_time * 1000).toLocaleTimeString()}</span>{" "}
              {h.action}{h.to_state && h.to_state !== h.from_state ? ` → ${h.to_state}` : ""}
              {h.note ? ` — “${h.note}”` : ""}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
