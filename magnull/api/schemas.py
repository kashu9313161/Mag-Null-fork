"""Wire format for the API: what /config returns and what /ws/live streams.

Writing the schema as Pydantic models makes it explicit, documents it in
FastAPI's /docs page, and lets the tests validate real frames against it.
"""

from pydantic import BaseModel, Field


class Site(BaseModel):
    """Where the (simulated) sensor sits."""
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
        description="Signal time covered by one frame. Smaller than 1/frame_rate: "
                    "the demo plays the simulated RF in slow motion.")
    source: str = Field(description="Where the IQ comes from, e.g. 'simulator'")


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
    t_s: float = Field(description="Stream signal time at the end of this frame")
    spectrum_db: list[float] = Field(description="Mean power per display bin over this frame")
    noise_floor_db: list[float] = Field(description="Percentile noise floor per display bin")
    bursts: list[BurstOut] = Field(description="Bursts whose start falls in this frame")
    sim_truth_position: Position = Field(
        description="SIMULATED drone position for display only. Ground truth from the "
                    "simulator, NOT an estimate produced by the RF pipeline.")
