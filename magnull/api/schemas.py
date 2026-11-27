"""Wire format for the API: what /config returns and what /ws/live streams.

Writing the schema as Pydantic models makes it explicit, documents it in
FastAPI's /docs page, and lets the tests validate real frames against it.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Site(BaseModel):
    """Where the sensor sits."""
    lat: float
    lon: float
    alt_m: float


class Config(BaseModel):
    site: Site
    sample_rate_hz: float
    fft_size: int
    display_bins: int = Field(description="Bins per streamed spectrum row (downsampled)")
    freq_start_hz: float = Field(description="Centre frequency of display bin 0, offset from tuning")
    freq_step_hz: float = Field(description="Spacing of display bins")
    frame_rate_hz: float
    signal_s_per_frame: float = Field(
        description="Signal time covered by one frame. Smaller than 1/frame_rate means "
                    "slow motion (simulator); equal means real time (RTL-SDR at 2.4 MS/s).")
    source: str = Field(description="Where the IQ comes from: simulator, replay or rtlsdr")
    centre_freq_hz: float = Field(
        description="RF frequency of offset 0 when the session started (0 = offsets only, "
                    "simulator). Each frame carries the current value.")
    time_ratio: float | None = Field(
        description="MEASURED signal seconds streamed per wall-clock second over the last "
                    "few seconds (1.0 = real time). None until enough frames were sent.")
    config_id: int = Field(description="Changes whenever the source changes; frames carry it")


class BurstOut(BaseModel):
    """A detected burst (from magnull.dsp.detect), times in stream signal time."""
    start_s: float
    end_s: float
    freq_hz: float
    bandwidth_hz: float
    snr_db: float
    peak_power_db: float
    contact_id: str | None = Field(
        None, description="Contact the tracker assigned this burst to (merges resolved); "
                          "computed by the pipeline from measurements only")


class Position(BaseModel):
    lat: float
    lon: float
    alt_m: float


# ---------------------------------------------------------------- P5 shared models
# Mirrored in ui/src/types.ts. See docs/PLAN.md section 3.

ContactState = Literal["TENTATIVE", "CONFIRMED", "QUIET", "LOST"]
WaveformType = Literal["narrowband_hopper", "wideband_ofdm", "fixed_carrier",
                       "swept_interferer", "unknown"]


class Uncertainty(BaseModel):
    """Position uncertainty: an ellipse (metres, degrees from north) or a covariance."""
    semi_major_m: float | None = None
    semi_minor_m: float | None = None
    orientation_deg: float | None = None
    covariance_enu: list[list[float]] | None = None


class Location(BaseModel):
    lat: float
    lon: float
    alt_m: float
    provenance: Literal["simulated_truth", "multi_sensor_estimate"] = Field(
        description="simulated_truth = simulator ground truth (evaluation only), "
                    "multi_sensor_estimate = computed by geolocation (P9)")
    uncertainty: Uncertainty | None = None


class RfEvidence(BaseModel):
    """Measured RF parameters of a contact, all from its own detected bursts."""
    centre_hz: float
    span_hz: float
    median_bandwidth_hz: float
    snr_now_db: float
    snr_median_db: float
    snr_peak_db: float
    power_series: list[list[float]] = Field(description="[burst start s, peak power dB]")
    recent_burst_count: int = Field(description="Bursts in the last 1 s of stream time")


class HopProfile(BaseModel):
    """Measured hop pattern. Below the evidence threshold every value is null and
    insufficient_evidence is true."""
    insufficient_evidence: bool
    n_bursts: int
    min_bursts: int
    channel_sequence_hz: list[float] | None
    active_channels: int | None
    channel_occupancy: list[list[float]] | None = Field(
        description="[channel centre Hz, share of bursts]")
    hop_interval_s: float | None
    jitter_s: float | None
    dwell_s: float | None
    duty_cycle: float | None
    stability: float | None
    method: str | None
    confidence: float | None


class ContactSnapshot(BaseModel):
    id: str = Field(description="C-0001 ...; never reused")
    state: ContactState
    first_heard_s: float
    last_heard_s: float
    n_bursts: int
    waveform_type: WaveformType = Field(description="From measured features only")
    waveform_reason: str
    rf: RfEvidence
    hop_profile: HopProfile
    classification: dict | None = Field(None, description="null until ML (P8)")
    location: Location | None = Field(None, description="null until geolocation (P9)")
    risk: dict | None = Field(None, description="P7 transparent risk score: score, terms, note")
    operator: dict | None = Field(None, description="P7 workflow state, next actions, history, "
                                                    "allowlist flag")
    unavailable: dict[str, str] = Field(description="Why each missing field is missing")


class Alert(BaseModel):
    t_s: float
    contact_id: str
    type: Literal["new_confirmed", "contact_quiet", "contact_lost", "hop_profile_change",
                  "swarm", "rf_silence_after_rise"]
    severity: Literal["info", "warning"]
    reason: str
    members: list[str] | None = Field(None, description="Swarm alert: the contacts in the group")


class EvalMatch(BaseModel):
    """SIMULATOR-ONLY evaluation: a contact compared with the true emitter it
    matches. Produced by magnull.eval, never by the RF pipeline."""
    contact_id: str
    truth_emitter_id: str | None
    truth_kind: str | None
    n_labelled: int
    n_unlabelled: int
    purity: float | None
    completeness: float | None
    measured_hop_interval_s: float | None
    true_hop_interval_s: float | None
    hop_interval_error: float | None = Field(description="|measured - true| / true")
    measured_bandwidth_hz: float
    true_bandwidth_hz: float | None
    measured_centre_hz: float
    true_centre_hz: float | None


class TruthTrack(BaseModel):
    """SIMULATION TRUTH: where the simulator placed an emitter. Not RF geolocation."""
    emitter_id: str
    position: Location


class ContactBurst(BaseModel):
    start_s: float
    end_s: float
    freq_hz: float
    bandwidth_hz: float
    snr_db: float
    peak_power_db: float


class ContactDetail(BaseModel):
    """GET /contacts/{id}: the snapshot plus the burst evidence behind it."""
    contact: ContactSnapshot
    bursts: list[ContactBurst] = Field(description="Bursts from the last 30 s of stream time")
    channel_histogram: list[list[float]] = Field(description="[channel centre Hz, burst count]")
    hop_interval_histogram: list[list[float]] = Field(
        description="[bin centre s, count] of start-to-start gaps")
    power_series: list[list[float]] = Field(description="[burst start s, peak power dB]")


class Frame(BaseModel):
    """One ~10 Hz update on /ws/live."""
    type: str = "frame"
    seq: int
    config_id: int = Field(description="Matches Config.config_id; refetch /config if it differs")
    t_s: float = Field(description="Stream signal time at the end of this frame")
    centre_freq_hz: float = Field(description="Tuned RF frequency for this frame (0 = simulator)")
    spectrum_db: list[float] = Field(description="Mean power per display bin over this frame")
    noise_floor_db: list[float] = Field(description="Percentile noise floor per display bin")
    bursts: list[BurstOut] = Field(description="Bursts whose start falls in this frame")
    contacts: list[ContactSnapshot] = Field(description="Active contacts at the end of this frame")
    alerts: list[Alert] = Field(description="Alerts raised during this frame")
    eval: list[EvalMatch] | None = Field(
        None, description="SIMULATOR ONLY: contacts vs ground truth (evaluation, not RF)")
    sim_truth_tracks: list[TruthTrack] | None = Field(
        None, description="SIMULATOR ONLY: true emitter positions for evaluation display. "
                          "Not computed by the RF pipeline; null for real or recorded RF.")


class SourceSpec(BaseModel):
    """Which source to run (POST /source, or MAGNULL_SOURCE at startup). Receive only."""
    kind: Literal["simulator", "rtlsdr", "replay"] = "simulator"
    centre_freq_hz: float = Field(433.92e6, description="RTL-SDR tuning / replay label")
    sample_rate_hz: float = Field(2.4e6, description="RTL-SDR rate / replay file rate")
    gain_db: float | None = Field(None, description="RTL-SDR manual gain; null = auto (AGC)")
    path: str | None = Field(None, description="Replay file, relative to the data directory")
    recording: str | None = Field(
        None, description="Replay a registered public recording by id (see GET /recordings); "
                          "its SigMF metadata supplies rate and centre frequency")
    scene: Literal["1", "5", "many"] = Field(
        "5", description="Simulator only: how many simulated drones (plus the oven). "
                         "'many' = 10 illustrative hoppers in a crowded band")


class TuneRequest(BaseModel):
    """Receiving controls only: where to listen and how much gain. No transmit."""
    centre_freq_hz: float | None = None
    gain_db: float | None = None
    auto_gain: bool = False


class SourceStatus(BaseModel):
    kind: str
    description: str
    realtime: bool
    sample_rate_hz: float
    centre_freq_hz: float
    gain_db: float | None
    tunable: bool
    min_freq_hz: float | None
    max_freq_hz: float | None
    gains_db: list[float]
    limits_note: str
    time_ratio: float | None
    dropped_blocks: int
    last_error: str | None = Field(description="Why the last source change or read failed")
    presets: list[dict]
    scene: str | None = Field(None, description="Simulator drone-count preset, else null")
    scene_options: list[str] = Field(default_factory=lambda: ["1", "5", "many"])
    recording: dict | None = Field(
        None, description="The public recording being replayed (title, description, citation), "
                          "else null")
    recordings: list[dict] = Field(
        default_factory=list, description="Registered public recordings and whether each is "
                                          "downloaded")
