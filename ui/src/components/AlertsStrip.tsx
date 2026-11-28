import { memo } from "react";
import { contactColor } from "../contactViews";
import type { Alert } from "../types";

const TYPE_TEXT: Record<string, string> = {
  new_confirmed: "New contact",
  contact_quiet: "Quiet",
  contact_lost: "Lost",
  hop_profile_change: "Profile change",
  swarm: "SWARM",
  rf_silence_after_rise: "RF silence (heuristic)",
};

/** In-app alerts with their reasons, newest first. Click one to select its contact. */
export const AlertsStrip = memo(function AlertsStrip({ alerts, onSelect }: { alerts: Alert[]; onSelect: (id: string) => void }) {
  return (
    <div className="alerts" role="log" aria-label="Alerts">
      <strong>Alerts</strong>
      {alerts.length === 0 && <span className="muted">none yet</span>}
      {alerts.slice(0, 12).map((a, i) => (
        <button key={`${a.t_s}-${a.contact_id}-${a.type}-${i}`} className={`alert alert-${a.severity}`}
          onClick={() => onSelect(a.contact_id)} title={a.reason}>
          <span className="sev">{a.severity === "warning" ? "▲" : "●"}</span>
          <i className="chip" style={{ background: contactColor(a.contact_id) }} />
          {a.type === "swarm" && a.members ? a.members.join(", ") : a.contact_id} · {TYPE_TEXT[a.type] ?? a.type} · <span className="muted">{a.reason}</span>
          <span className="muted"> @ {a.t_s.toFixed(2)} s</span>
        </button>
      ))}
    </div>
  );
});
