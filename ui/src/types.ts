// Mirrors magnull/api/schemas.py. Keep the two in sync.

export interface Site {
  lat: number;
  lon: number;
  alt_m: number;
}

export interface Config {
  site: Site;
  sample_rate_hz: number;
  fft_size: number;
  display_bins: number;
  freq_start_hz: number;
  freq_step_hz: number;
  frame_rate_hz: number;
  signal_s_per_frame: number;
  source: string;
  centre_freq_hz: number;
  /** MEASURED signal seconds per wall second (1 = real time); null until known. */
  time_ratio: number | null;
  config_id: number;
}

export interface Burst {
  start_s: number;
  end_s: number;
  freq_hz: number;
  bandwidth_hz: number;
  snr_db: number;
  peak_power_db: number;
  /** Contact the tracker assigned this burst to (computed, merges resolved). */
  contact_id?: string | null;
}

export interface Frame {
  type: "frame";
  seq: number;
  config_id: number;
  t_s: number;
  /** Tuned RF frequency for this frame; 0 for the simulator (offsets only). */
  centre_freq_hz: number;
  spectrum_db: number[];
  noise_floor_db: number[];
  bursts: Burst[];
  /** Active contacts at the end of this frame (computed by the RF pipeline). */
  contacts: ContactSnapshot[];
  /** Alerts raised during this frame. */
  alerts: Alert[];
  /** SIMULATOR ONLY: evaluation of contacts against ground truth. Not RF output. */
  eval: EvalMatch[] | null;
  /** SIMULATOR ONLY: true emitter positions. SIMULATION TRUTH — NOT RF GEOLOCATION.
   *  Null whenever the source is real or recorded RF. */
  sim_truth_tracks: TruthTrack[] | null;
}

// ---- P5 shared models (docs/PLAN.md section 3)

export type ContactState = "TENTATIVE" | "CONFIRMED" | "QUIET" | "LOST";
export type WaveformType =
  | "narrowband_hopper"
  | "wideband_ofdm"
  | "fixed_carrier"
  | "swept_interferer"
  | "unknown";

export interface Uncertainty {
  semi_major_m: number | null;
  semi_minor_m: number | null;
  orientation_deg: number | null;
  covariance_enu: number[][] | null;
}

export interface Location {
  lat: number;
  lon: number;
  alt_m: number;
  provenance: "simulated_truth" | "multi_sensor_estimate";
  uncertainty: Uncertainty | null;
}

export interface RfEvidence {
  centre_hz: number;
  span_hz: number;
  median_bandwidth_hz: number;
  snr_now_db: number;
  snr_median_db: number;
  snr_peak_db: number;
  /** [burst start s, peak power dB] */
  power_series: [number, number][];
  recent_burst_count: number;
}

/** When insufficient_evidence is true every measured value is null. */
export interface HopProfile {
  insufficient_evidence: boolean;
  n_bursts: number;
  min_bursts: number;
  channel_sequence_hz: number[] | null;
  active_channels: number | null;
  /** [channel centre Hz, share of bursts] */
  channel_occupancy: [number, number][] | null;
  hop_interval_s: number | null;
  jitter_s: number | null;
  dwell_s: number | null;
  duty_cycle: number | null;
  stability: number | null;
  method: string | null;
  confidence: number | null;
}

export interface ContactSnapshot {
  id: string;
  state: ContactState;
  first_heard_s: number;
  last_heard_s: number;
  n_bursts: number;
  waveform_type: WaveformType;
  waveform_reason: string;
  rf: RfEvidence;
  hop_profile: HopProfile;
  classification: Record<string, unknown> | null;
  location: Location | null;
  risk: Risk | null;
  operator: OperatorState | null;
  /** Why each unavailable field is unavailable. */
  unavailable: Record<string, string>;
}

export interface Alert {
  t_s: number;
  contact_id: string;
  type: "new_confirmed" | "contact_quiet" | "contact_lost" | "hop_profile_change" | "swarm"
    | "rf_silence_after_rise";
  severity: "info" | "warning";
  reason: string;
  /** Swarm alert only: the contacts in the group. */
  members?: string[] | null;
}

// ---- P7 operator layer (magnull/ops)

export interface RiskTerm {
  name: string;
  value: number;
  weight: number;
  contribution: number;
  reason: string;
}

export interface Risk {
  score: number;
  terms: RiskTerm[];
  note: string;
}

export interface ActionRecord {
  wall_time: number;
  contact_id: string;
  action: string;
  from_state: string | null;
  to_state: string | null;
  note: string;
  classification: string | null;
  disposition: string | null;
}

export type WorkflowState = "NEW" | "ACKNOWLEDGED" | "CLASSIFIED" | "DISPOSITION" | "CLOSED";

export interface OperatorState {
  state: WorkflowState;
  classification: string | null;
  disposition: string | null;
  next_actions: string[];
  history: ActionRecord[];
  allowlisted: boolean;
  allowlist_label: string | null;
}

export interface HistoryRange {
  session: number;
  t0_s: number | null;
  t1_s: number | null;
  n_snapshots: number;
}

export interface HistoryAt {
  session: number;
  t_s: number;
  contacts: ContactSnapshot[];
  bursts: Burst[];
  alerts: Alert[];
}

export interface EvalMatch {
  contact_id: string;
  truth_emitter_id: string | null;
  truth_kind: string | null;
  n_labelled: number;
  n_unlabelled: number;
  purity: number | null;
  completeness: number | null;
  measured_hop_interval_s: number | null;
  true_hop_interval_s: number | null;
  hop_interval_error: number | null;
  measured_bandwidth_hz: number;
  true_bandwidth_hz: number | null;
  measured_centre_hz: number;
  true_centre_hz: number | null;
}

export interface TruthTrack {
  emitter_id: string;
  position: Location;
}

export interface ContactBurst {
  start_s: number;
  end_s: number;
  freq_hz: number;
  bandwidth_hz: number;
  snr_db: number;
  peak_power_db: number;
}

export interface ContactDetail {
  contact: ContactSnapshot;
  bursts: ContactBurst[];
  channel_histogram: [number, number][];
  hop_interval_histogram: [number, number][];
  power_series: [number, number][];
}

export type LinkStatus = "connecting" | "live" | "reconnecting";

export type SourceKind = "simulator" | "rtlsdr" | "replay";
/** How many simulated drones the simulator source creates (plus the oven). */
export type SceneOption = "1" | "5" | "many";

export interface Preset {
  name: string;
  centre_freq_hz: number;
  band: string;
  source: string;
  note: string;
}

export interface SourceStatus {
  kind: SourceKind;
  description: string;
  realtime: boolean;
  sample_rate_hz: number;
  centre_freq_hz: number;
  gain_db: number | null;
  tunable: boolean;
  min_freq_hz: number | null;
  max_freq_hz: number | null;
  gains_db: number[];
  limits_note: string;
  time_ratio: number | null;
  dropped_blocks: number;
  last_error: string | null;
  presets: Preset[];
  /** Simulator drone-count preset ("1" | "5" | "many"), null for other sources. */
  scene: SceneOption | null;
  scene_options: SceneOption[];
  /** The public recording being replayed, else null. */
  recording: RecordingInfo | null;
  recordings: RecordingInfo[];
}

/** A registered public RF recording (GET /recordings), with its CC BY attribution. */
export interface RecordingInfo {
  id: string;
  title: string;
  /** Only what the dataset itself says about the recording. */
  description: string;
  citation: string;
  licence: string;
  licence_url: string;
  doi: string;
  url: string;
  sample_rate_hz: number;
  centre_freq_hz: number;
  size_bytes: number;
  available: boolean;
}

export interface SourceSpec {
  kind: SourceKind;
  centre_freq_hz?: number;
  sample_rate_hz?: number;
  gain_db?: number | null;
  path?: string;
  scene?: SceneOption;
  recording?: string;
}

/** Inputs the operator can change; all defaults are illustrative assumptions. */
export interface CoverageInputs {
  emitter_eirp_dbm: number;
  emitter_bandwidth_hz: number;
  noise_figure_db: number;
  required_snr_db: number;
}

export interface Coverage {
  site: Site;
  inputs: CoverageInputs & { freq_hz: number; emitter_height_m: number; rx_height_m: number;
    rx_antenna_gain_dbi: number; misc_losses_db: number };
  sensitivity_dbm: number;
  max_path_loss_db: number;
  free_space_range_m: number;
  radio_horizon_m: number;
  range_m: number;
  limited_by: string;
  reference_m: number;
  fspl_at_reference_db: number;
  received_at_reference_dbm: number;
  margin_at_reference_db: number;
  assumptions: string;
}
