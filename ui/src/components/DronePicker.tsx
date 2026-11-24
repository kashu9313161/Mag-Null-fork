import type { SceneOption, SourceSpec, SourceStatus } from "../types";

const LABELS: Record<SceneOption, string> = { "1": "1", "5": "5", many: "many" };
const HINTS: Record<SceneOption, string> = {
  "1": "One simulated drone plus the oven interferer.",
  "5": "Five simulated drones with distinct RF fingerprints, plus the oven.",
  many: "Ten simulated drones in a crowded band, plus the oven. Hops collide, so expect some mixed or split contacts: that is the point of this preset.",
};

interface Props {
  status: SourceStatus | null;
  busy: boolean;
  select: (spec: SourceSpec) => void;
}

/** Chooses how many drones the SIMULATOR creates. Picking one while a real
 *  receiver is running switches the source back to the simulator. */
export function DronePicker({ status, busy, select }: Props) {
  const options = status?.scene_options ?? (["1", "5", "many"] as SceneOption[]);
  const current = status?.kind === "simulator" ? status.scene : null;
  return (
    <div className="drone-picker" role="group" aria-label="Simulated drones">
      <span>Simulated drones</span>
      {options.map((o) => (
        <button
          key={o}
          className={current === o ? "on" : ""}
          aria-pressed={current === o}
          disabled={busy}
          title={HINTS[o] + (status && status.kind !== "simulator" ? " (switches the source to the simulator)" : "")}
          onClick={() => current !== o && select({ kind: "simulator", scene: o })}
        >
          {LABELS[o]}
        </button>
      ))}
    </div>
  );
}
