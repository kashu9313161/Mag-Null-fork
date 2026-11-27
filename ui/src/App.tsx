import { useEffect, useRef, useState } from "react";
import { AlertsStrip } from "./components/AlertsStrip";
import { BurstList } from "./components/BurstList";
import { ContactsRail } from "./components/ContactsRail";
import { ContactViews } from "./components/ContactViews";
import { DronePicker } from "./components/DronePicker";
import { Globe } from "./components/Globe";
import { Inspector } from "./components/Inspector";
import { CoveragePanel, SourcePanel } from "./components/LiveRfPanel";
import { Spectrum } from "./components/Spectrum";
import { Waterfall } from "./components/Waterfall";
import type { ContactSnapshot } from "./types";
import { useLive } from "./useLive";
import { useWatchCentre } from "./useWatchCentre";
import { BACKEND_HINT, DEFAULT_COVERAGE_INPUTS, useCoverage, useSource } from "./useSource";

const STATUS_TEXT = { connecting: "Connecting", live: "Live", reconnecting: "Reconnecting" };
type Page = "console" | "live";

export function App() {
  const [page, setPage] = useState<Page>("console");
  const { config, status, frame, bursts, table, alerts, fps } = useLive();
  const source = useSource(true); // polled on both pages: the drone picker lives in the header
  const [inputs, setInputs] = useState(DEFAULT_COVERAGE_INPUTS);
  const tunedHz = source.status?.centre_freq_hz || undefined;
  const coverage = useCoverage(page === "live", inputs, tunedHz);
  const watch = useWatchCentre(page === "live", config?.site ?? null);

  // Console state: the selected contact drives every panel.
  const [selected, setSelected] = useState<string | null>(null);
  const [showEval, setShowEval] = useState(false);
  const [mapOpen, setMapOpen] = useState(true);
  const lastSnap = useRef(new Map<string, ContactSnapshot>());
  const contacts = frame?.contacts ?? [];
  for (const c of contacts) lastSnap.current.set(c.id, c);
  const activeSel = contacts.find((c) => c.id === selected) ?? null;
  const shownSel = activeSel ?? (selected ? lastSnap.current.get(selected) ?? null : null);

  // Pick the busiest confirmed contact once, so the console never opens empty.
  useEffect(() => {
    if (selected || !contacts.length) return;
    const confirmed = contacts.filter((c) => c.state === "CONFIRMED");
    if (confirmed.length) setSelected([...confirmed].sort((a, b) => b.n_bursts - a.n_bursts)[0].id);
  }, [contacts, selected]);
  // A source switch restarts the picture.
  useEffect(() => {
    setSelected(null);
    lastSnap.current.clear();
  }, [config?.config_id]);

  const evalAvailable = frame?.eval != null;
  const evalMatch = frame?.eval?.find((m) => m.contact_id === selected) ?? null;
  const heard = contacts.filter((c) => c.state === "CONFIRMED" || c.state === "QUIET").length;

  const tuned = (frame?.centre_freq_hz ?? 0) > 0;
  const slowMotion = config ? 1 / config.frame_rate_hz / config.signal_s_per_frame : null;
  const motionText =
    slowMotion && slowMotion > 1.5
      ? ` RF shown ${slowMotion.toFixed(0)}× slow motion.`
      : " Each row is 100 ms of signal (real-time pacing).";

  const spectrum = (
    <section>
      <h2>Spectrum</h2>
      <p className="caption">
        Power (dB) vs {tuned ? "frequency (MHz)" : "frequency offset (MHz)"}. Grey: percentile noise floor.
      </p>
      <Spectrum config={config} frame={frame} />
    </section>
  );
  const waterfall = (
    <section>
      <h2>Waterfall</h2>
      <p className="caption">
        Newest at top. Burst marks coloured per contact; selected bright with white edges.{motionText}
      </p>
      <Waterfall config={config} frame={frame} selected={page === "console" ? selected : null} />
    </section>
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
      {page === "console" && <AlertsStrip alerts={alerts} onSelect={setSelected} />}

      <main className={`layout layout-${page}${page === "console" && !mapOpen ? " map-closed" : ""}`}>
        {/* Always the first child, so the one Cesium viewer survives tab switches. */}
        <Globe
          className="area-globe"
          config={config}
          frame={frame}
          coverage={page === "live" ? coverage : null}
          page={page}
          watch={page === "live" ? watch : null}
          showTruth={page === "console" && showEval}
          heard={heard}
        />

        {page === "console" ? (
          <>
            <aside className="area-rail">
              <ContactsRail contacts={contacts} nowS={frame?.t_s ?? 0} tuned={tuned}
                selected={selected} onSelect={setSelected} />
            </aside>
            <div className="area-centre">
              <button className="map-toggle" onClick={() => setMapOpen(!mapOpen)} aria-expanded={mapOpen}>
                {mapOpen ? "▾ Hide map" : "▸ Show map"} <span className="muted">(context)</span>
              </button>
              {spectrum}
              {waterfall}
              <section>
                <h2>Selected contact — RF views</h2>
                <ContactViews table={table} selected={selected} />
              </section>
            </div>
            <aside className="area-inspector">
              <Inspector contact={shownSel} active={!!activeSel} tuned={tuned} evalMatch={evalMatch}
                evalAvailable={evalAvailable} showEval={showEval} onToggleEval={setShowEval} />
            </aside>
          </>
        ) : (
          <aside className="panels scroll area-panels">
            <section>
              <h2>Source</h2>
              <SourcePanel {...source} />
            </section>
            {spectrum}
            {waterfall}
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
