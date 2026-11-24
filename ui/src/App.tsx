import { BurstList } from "./components/BurstList";
import { Globe } from "./components/Globe";
import { Spectrum } from "./components/Spectrum";
import { Waterfall } from "./components/Waterfall";
import { useLive } from "./useLive";

const STATUS_TEXT = { connecting: "Connecting", live: "Live", reconnecting: "Reconnecting" };

export function App() {
  const { config, status, frame, bursts, fps } = useLive();
  const slowMotion = config ? 1 / config.frame_rate_hz / config.signal_s_per_frame : null;

  return (
    <div className="app">
      <header className="masthead">
        <div>
          <h1>MAG_NULL</h1>
          <p className="dek">Passive RF awareness — receive only</p>
        </div>
        <div className="meta">
          <span className={`link link-${status}`}>
            <i /> {STATUS_TEXT[status]}
          </span>
          <span>{fps.toFixed(1)} frames/s</span>
          <span>seq {frame?.seq ?? "—"}</span>
          <span>source: {config?.source ?? "—"}</span>
        </div>
      </header>

      <main className="layout">
        <Globe config={config} frame={frame} />

        <aside className="panels">
          <section>
            <h2>Spectrum</h2>
            <p className="caption">
              Power (dB) vs frequency offset (MHz). Grey: percentile noise floor.
            </p>
            <Spectrum config={config} frame={frame} />
          </section>

          <section>
            <h2>Waterfall</h2>
            <p className="caption">
              Newest at top. Cyan ticks: CA-CFAR burst starts.
              {slowMotion && ` Simulated RF shown ${slowMotion.toFixed(0)}× slow motion.`}
            </p>
            <Waterfall config={config} frame={frame} />
          </section>

          <section className="grow">
            <h2>Recent bursts</h2>
            <BurstList bursts={bursts} />
          </section>
        </aside>
      </main>
    </div>
  );
}
