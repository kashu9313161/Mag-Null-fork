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
  t_s: number;
  spectrum_db: number[];
  noise_floor_db: number[];
  bursts: Burst[];
  /** SIMULATED drone position: simulator ground truth for display, not an estimate. */
  sim_truth_position: Site;
}

export type LinkStatus = "connecting" | "live" | "reconnecting";
