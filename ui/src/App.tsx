import { useState } from "react";
import { BurstList } from "./components/BurstList";
import { DronePicker } from "./components/DronePicker";
import { Globe } from "./components/Globe";
import { CoveragePanel, SourcePanel } from "./components/LiveRfPanel";
import { Spectrum } from "./components/Spectrum";
import { Waterfall } from "./components/Waterfall";
import { useLive } from "./useLive";
import { useWatchCentre } from "./useWatchCentre";
import { BACKEND_HINT, DEFAULT_COVERAGE_INPUTS, useCoverage, useSource } from "./useSource";

const STATUS_TEXT = { connecting: "Connecting", live: "Live", reconnecting: "Reconnecting" };
type Page = "console" | "live";

export function App() {
  const [page, setPage] = useState<Page>("console");
  const { config, status, frame, bursts, fps } = useLive();
  const source = useSource(true); // polled on both pages: the drone picker lives in the header
  const [inputs, setInputs] = useState(DEFAULT_COVERAGE_INPUTS);
  const tunedHz = source.status?.centre_freq_hz || undefined;
  const coverage = useCoverage(page === "live", inputs, tunedHz);
  const watch = useWatchCentre(page === "live", config?.site ?? null);

  const tuned = (frame?.centre_freq_hz ?? 0) > 0;
  const slowMotion = config ? 1 / config.frame_rate_hz / config.signal_s_per_frame : null;
  const motionText =
    slowMotion && slowMotion > 1.5
      ? ` Simulated RF shown ${slowMotion.toFixed(0)}× slow motion.`
      : " Each row is 100 ms of signal (real-time pacing).";

  const rfPanels = (
    <>
      <section>
        <h2>Spectrum</h2>
        <p className="caption">
          Power (dB) vs {tuned ? "frequency (MHz)" : "frequency offset (MHz)"}. Grey: percentile noise floor.
        </p>
        <Spectrum config={config} frame={frame} />
      </section>

      <section>
        <h2>Waterfall</h2>
        <p className="caption">
          Newest at top. Cyan ticks: CA-CFAR burst starts.{motionText}
        </p>
        <Waterfall config={config} frame={frame} />
      </section>
    </>
  );

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <div>
            <h1>MAG_NULL</h1>
            <p className="dek">Passive RF awareness — receive only</p>
          </div>
          <nav className="tabs" aria-label="Pages">
            <button className={page === "console" ? "on" : ""} onClick={() => setPage("console")}>
              Console
            </button>
            <button className={page === "live" ? "on" : ""} onClick={() => setPage("live")}>
              Live RF
            </button>
          </nav>
        </div>
        <div className="meta">
          <span className={`link link-${status}`}>
            <i /> {STATUS_TEXT[status]}
          </span>
          <span>{fps.toFixed(1)} frames/s</span>
          <span>seq {frame?.seq ?? "—"}</span>
          <DronePicker status={source.status} busy={source.busy} select={source.select} />
          <span>source: {config?.source ?? "—"}</span>
          {tuned && <span>{(frame!.centre_freq_hz / 1e6).toFixed(3)} MHz</span>}
        </div>
      </header>

      {status === "reconnecting" && <p className="warn banner">{BACKEND_HINT}</p>}

      <main className="layout">
        <Globe
          config={config}
          frame={frame}
          coverage={page === "live" ? coverage : null}
          page={page}
          watch={page === "live" ? watch : null}
        />

        {page === "console" ? (
          <aside className="panels">
            {rfPanels}
            <section className="grow">
              <h2>Recent bursts</h2>
              <BurstList bursts={bursts} tuned={tuned} />
            </section>
          </aside>
        ) : (
          <aside className="panels scroll">
            <section>
              <h2>Source</h2>
              <SourcePanel {...source} />
            </section>
            {rfPanels}
            <section>
              <h2>Coverage estimate</h2>
              <CoveragePanel inputs={inputs} onChange={setInputs} coverage={coverage} />
            </section>
            <section>
              <h2>Recent bursts</h2>
              <BurstList bursts={bursts.slice(0, 15)} tuned={tuned} />
            </section>
          </aside>
        )}
      </main>
    </div>
  );
}
