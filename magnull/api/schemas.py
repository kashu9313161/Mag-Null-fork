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


class Position(BaseModel):
    lat: float
    lon: float
    alt_m: float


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
    sim_truth_position: Position | None = Field(
        description="SIMULATED drone position for display only (simulator source only). "
                    "Ground truth from the simulator, NOT an estimate produced by the RF "
                    "pipeline. Always null for real or recorded RF.")


class SourceSpec(BaseModel):
    """Which source to run (POST /source, or MAGNULL_SOURCE at startup). Receive only."""
    kind: Literal["simulator", "rtlsdr", "replay"] = "simulator"
    centre_freq_hz: float = Field(433.92e6, description="RTL-SDR tuning / replay label")
    sample_rate_hz: float = Field(2.4e6, description="RTL-SDR rate / replay file rate")
    gain_db: float | None = Field(None, description="RTL-SDR manual gain; null = auto (AGC)")
    path: str | None = Field(None, description="Replay file, relative to the data directory")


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
