import { useEffect, useState } from "react";
import type {
  Coverage,
  CoverageInputs,
  RecordingInfo,
  SourceKind,
  SourceSpec,
  SourceStatus,
} from "../types";

const KINDS: { kind: SourceKind; label: string }[] = [
  { kind: "simulator", label: "Simulator" },
  { kind: "rtlsdr", label: "RTL-SDR" },
  { kind: "replay", label: "Replay file" },
];

const mhz = (hz: number, d = 3) => (hz / 1e6).toFixed(d);

interface SourceProps {
  status: SourceStatus | null;
  busy: boolean;
  error: string | null;
  select: (spec: SourceSpec) => void;
  tune: (hz: number) => void;
  setGain: (db: number | null) => void;
}

/** Source picker, status and receiving controls (centre frequency, gain). */
export function SourcePanel({ status, busy, error, select, tune, setGain }: SourceProps) {
  const [freqText, setFreqText] = useState("433.920");
  const [replayPath, setReplayPath] = useState("capture.cu8");
  const [replayRate, setReplayRate] = useState("2.4");
  const [replayFreq, setReplayFreq] = useState("433.920");

  // Keep the frequency box in step with the receiver when it changes elsewhere.
  useEffect(() => {
    if (status?.tunable) setFreqText(mhz(status.centre_freq_hz));
  }, [status?.tunable, status?.centre_freq_hz]);

  const startRtl = () => select({ kind: "rtlsdr", centre_freq_hz: Number(freqText) * 1e6 });
  const ratio = status?.time_ratio;

  return (
    <>
      <div className="seg" role="group" aria-label="Signal source">
        {KINDS.map(({ kind, label }) => (
          <button
            key={kind}
            className={status?.kind === kind ? "on" : ""}
            disabled={busy}
            onClick={() =>
              kind === "rtlsdr"
                ? startRtl()
                : kind === "replay"
                  ? select({
                      kind,
                      path: replayPath,
                      sample_rate_hz: Number(replayRate) * 1e6,
                      centre_freq_hz: Number(replayFreq) * 1e6,
                    })
                  : select({ kind, scene: status?.scene ?? "5" })
            }
          >
            {label}
          </button>
        ))}
      </div>

      <dl className="kv">
        <dt>Running</dt>
        <dd>{status?.description ?? "—"}</dd>
        <dt>Time ratio</dt>
        <dd>
          {ratio == null ? "measuring…" : `${ratio.toFixed(3)}× real time`}
          {ratio != null && ratio < 0.9 && status?.realtime && " (pipeline behind: samples dropped)"}
          {status?.kind === "simulator" && ratio != null && " (slow motion, by design)"}
        </dd>
        {status?.realtime && (
          <>
            <dt>Dropped</dt>
            <dd>{status.dropped_blocks} blocks</dd>
          </>
        )}
      </dl>

      {(error || status?.last_error) && <p className="warn">{error ?? status?.last_error}</p>}

      {status?.recording && <RecordingCard rec={status.recording} active />}

      <p className="caption">
        RTL-SDR tunes roughly 24–1766 MHz (approximate, tuner-dependent).{" "}
        <strong>2.4 GHz and 5.8 GHz drone links are out of its reach</strong> — only sub-GHz
        bands such as 433 / 868 / 915 MHz can be watched. Receive only.
      </p>

      {status?.kind === "replay" || !status?.tunable ? null : (
        <div className="controls">
          <label>
            Centre (MHz)
            <input value={freqText} onChange={(e) => setFreqText(e.target.value)} inputMode="decimal" />
          </label>
          <button disabled={busy} onClick={() => tune(Number(freqText) * 1e6)}>
            Tune
          </button>
          <label>
            Gain
            <select
              value={status.gain_db == null ? "auto" : String(status.gain_db)}
              onChange={(e) => setGain(e.target.value === "auto" ? null : Number(e.target.value))}
              disabled={busy}
            >
              <option value="auto">auto (AGC)</option>
              {status.gains_db.map((g) => (
                <option key={g} value={String(g)}>
                  {g.toFixed(1)} dB
                </option>
              ))}
            </select>
          </label>
        </div>
      )}

      {status && status.kind !== "replay" && (
        <div className="presets">
          {status.presets.map((p) => (
            <button
              key={p.name}
              disabled={busy}
              title={`${p.band} — ${p.source}. ${p.note} Centre frequency is illustrative.`}
              onClick={() => {
                setFreqText(mhz(p.centre_freq_hz));
                if (status.tunable) tune(p.centre_freq_hz);
              }}
            >
              {p.name}
              <span>{mhz(p.centre_freq_hz, 2)}</span>
            </button>
          ))}
        </div>
      )}
      {status && !status.tunable && status.kind !== "replay" && (
        <p className="caption">Pick a preset, then press RTL-SDR to start the dongle there.</p>
      )}

      {status && status.recordings.length > 0 && !status.recording && (
        <div className="recordings">
          <p className="caption">Public drone recordings (real RF, replayed):</p>
          {status.recordings.map((r) => (
            <div key={r.id}>
              <button
                disabled={busy || !r.available}
                onClick={() => select({ kind: "replay", recording: r.id })}
              >
                <span className="tag tag-replay">REPLAY</span>
                {r.title}
              </button>
              {!r.available && (
                <p className="caption">
                  Not downloaded ({(r.size_bytes / 1e6).toFixed(0)} MB). Run{" "}
                  <code>python -m scripts.fetch_recording --id {r.id}</code>
                </p>
              )}
              <RecordingCard rec={r} />
            </div>
          ))}
        </div>
      )}

      {status?.kind !== "rtlsdr" && (
        <details className="replay">
          <summary>Replay settings (file under data/)</summary>
          <div className="controls">
            <label>
              File
              <input value={replayPath} onChange={(e) => setReplayPath(e.target.value)} />
            </label>
            <label>
              MS/s
              <input value={replayRate} onChange={(e) => setReplayRate(e.target.value)} inputMode="decimal" />
            </label>
            <label>
              Centre MHz
              <input value={replayFreq} onChange={(e) => setReplayFreq(e.target.value)} inputMode="decimal" />
            </label>
          </div>
          <p className="caption">.cu8 (rtl_sdr / scripts.record_iq) or .cfile (complex64). Raw files carry no metadata.</p>
        </details>
      )}
    </>
  );
}

/** Dataset description and CC BY attribution for a public recording. */
function RecordingCard({ rec, active = false }: { rec: RecordingInfo; active?: boolean }) {
  return (
    <div className={`rec-card${active ? " active" : ""}`}>
      {active && (
        <p>
          <span className="tag tag-replay">REPLAY</span>
          <strong>{rec.title}</strong>
        </p>
      )}
      <p>{rec.description}</p>
      <p className="caption">
        {(rec.sample_rate_hz / 1e6).toFixed(0)} MS/s at {(rec.centre_freq_hz / 1e9).toFixed(2)} GHz.
        Recorded RF from a public dataset, looped — not a live receiver.
      </p>
      <p className="cite">
        {rec.citation}{" "}
        <a href={rec.url} target="_blank" rel="noreferrer">
          doi:{rec.doi}
        </a>{" "}
        ·{" "}
        <a href={rec.licence_url} target="_blank" rel="noreferrer">
          {rec.licence}
        </a>
      </p>
    </div>
  );
}

interface CoverageProps {
  inputs: CoverageInputs;
  onChange: (c: CoverageInputs) => void;
  coverage: Coverage | null;
}

const FIELDS: { key: keyof CoverageInputs; label: string; scale: number; unit: string }[] = [
  { key: "emitter_eirp_dbm", label: "Emitter EIRP", scale: 1, unit: "dBm" },
  { key: "emitter_bandwidth_hz", label: "Emitter BW", scale: 1e3, unit: "kHz" },
  { key: "noise_figure_db", label: "Noise figure", scale: 1, unit: "dB" },
  { key: "required_snr_db", label: "Required SNR", scale: 1, unit: "dB" },
];

/** Link-budget inputs and the computed free-space range. */
export function CoveragePanel({ inputs, onChange, coverage }: CoverageProps) {
  const [text, setText] = useState(() =>
    Object.fromEntries(FIELDS.map((f) => [f.key, String(inputs[f.key] / f.scale)])),
  );
  const edit = (key: keyof CoverageInputs, scale: number, v: string) => {
    setText({ ...text, [key]: v });
    const n = Number(v);
    if (v.trim() !== "" && Number.isFinite(n) && (key !== "emitter_bandwidth_hz" || n > 0)) {
      onChange({ ...inputs, [key]: n * scale });
    }
  };
  const km = (m: number) => `${(m / 1000).toFixed(1)} km`;

  return (
    <>
      <div className="controls grid">
        {FIELDS.map((f) => (
          <label key={f.key}>
            {f.label} ({f.unit})
            <input value={text[f.key]} onChange={(e) => edit(f.key, f.scale, e.target.value)} inputMode="decimal" />
          </label>
        ))}
      </div>
      {coverage && (
        <dl className="kv">
          <dt>Frequency</dt>
          <dd>{mhz(coverage.inputs.freq_hz)} MHz</dd>
          <dt>Sensitivity</dt>
          <dd>{coverage.sensitivity_dbm.toFixed(1)} dBm</dd>
          <dt>Free-space range</dt>
          <dd>{km(coverage.free_space_range_m)}</dd>
          <dt>Radio horizon</dt>
          <dd>
            {km(coverage.radio_horizon_m)} (rx {coverage.inputs.rx_height_m} m, emitter{" "}
            {coverage.inputs.emitter_height_m} m)
          </dd>
          <dt>Drawn range</dt>
          <dd>
            <strong>{km(coverage.range_m)}</strong> — limited by {coverage.limited_by}
          </dd>
          <dt>At {km(coverage.reference_m)}</dt>
          <dd>
            FSPL {coverage.fspl_at_reference_db.toFixed(1)} dB, margin{" "}
            {coverage.margin_at_reference_db >= 0 ? "+" : ""}
            {coverage.margin_at_reference_db.toFixed(1)} dB
          </dd>
        </dl>
      )}
      <p className="caption">
        All inputs are illustrative assumptions (gain {coverage?.inputs.rx_antenna_gain_dbi ?? 2.15} dBi
        dipole, {coverage?.inputs.misc_losses_db ?? 2} dB losses). Free space only: real range with
        terrain, buildings and foliage is usually much shorter.
      </p>
    </>
  );
}
