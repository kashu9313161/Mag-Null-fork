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
  /** SIMULATED drone position: simulator ground truth for display, not an estimate.
   *  Null whenever the source is real or recorded RF. */
  sim_truth_position: Site | null;
}

export type LinkStatus = "connecting" | "live" | "reconnecting";

export type SourceKind = "simulator" | "rtlsdr" | "replay";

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
}

export interface SourceSpec {
  kind: SourceKind;
  centre_freq_hz?: number;
  sample_rate_hz?: number;
  gain_db?: number | null;
  path?: string;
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
