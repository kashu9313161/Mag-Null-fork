"""Free-space link budget: how far away could an assumed emitter be heard?

This is an ESTIMATE for orientation, not a measured coverage map. It assumes:
  * free space -- no terrain, buildings, foliage, multipath or rain;
  * a smooth spherical Earth only for the separate radio-horizon figure;
  * an assumed emitter (power, bandwidth) that you choose. Every default below
    is ILLUSTRATIVE, not taken from a specific drone or radio.
Terrain masking, Fresnel-zone clearance and diffraction are Phase 8.

The chain, in dB so that multiplications become additions:

  received power  Pr = EIRP + Gr - L_misc - FSPL(d, f)                 [dBm]
  sensitivity     S  = -174 dBm/Hz + 10 log10(B) + NF + SNR_required   [dBm]
  detectable while Pr >= S, so the largest such d is the free-space range.

  FSPL(d, f) = 20 log10(d) + 20 log10(f) - 147.55, d in metres, f in hertz.
  It comes from Friis: FSPL = (4 pi d f / c)^2; 20 log10(4 pi / c) = -147.55 dB.

  -174 dBm/Hz is thermal noise power density kT at T = 290 K
  (k = 1.380649e-23 J/K: 10 log10(k * 290 * 1000) = -173.98 dBm/Hz).
"""

import math
from dataclasses import asdict, dataclass

C_M_S = 299_792_458.0
THERMAL_NOISE_DBM_HZ = -174.0          # kT at 290 K, rounded (see module docstring)
FSPL_CONSTANT_DB = 20 * math.log10(4 * math.pi / C_M_S)   # = -147.55 dB
EARTH_RADIUS_M = 6_371_000.0
K_FACTOR = 4 / 3                       # commonly used median effective-Earth-radius factor


def fspl_db(distance_m: float, freq_hz: float) -> float:
    """Free-space path loss in dB (isotropic antennas)."""
    if distance_m <= 0 or freq_hz <= 0:
        raise ValueError("distance and frequency must be positive")
    return 20 * math.log10(distance_m) + 20 * math.log10(freq_hz) + FSPL_CONSTANT_DB


def distance_for_fspl(path_loss_db: float, freq_hz: float) -> float:
    """Inverse of `fspl_db`: the distance at which free space loses `path_loss_db`."""
    return 10 ** ((path_loss_db - 20 * math.log10(freq_hz) - FSPL_CONSTANT_DB) / 20)


def thermal_noise_dbm(bandwidth_hz: float) -> float:
    """Thermal noise power in `bandwidth_hz` at 290 K."""
    return THERMAL_NOISE_DBM_HZ + 10 * math.log10(bandwidth_hz)


def sensitivity_dbm(bandwidth_hz: float, noise_figure_db: float, required_snr_db: float) -> float:
    """Weakest signal the receiver can detect: noise floor + NF + required SNR."""
    return thermal_noise_dbm(bandwidth_hz) + noise_figure_db + required_snr_db


def radio_horizon_m(h_rx_m: float, h_tx_m: float, k: float = K_FACTOR) -> float:
    """Line-of-sight distance over a smooth Earth, both antennas' horizons added.

    Each antenna at height h sees sqrt(2 k R h) metres to its horizon (k = 4/3
    bends the ray with average atmospheric refraction). Beyond the sum, the Earth
    itself blocks the path, whatever free space says.
    """
    return math.sqrt(2 * k * EARTH_RADIUS_M) * (math.sqrt(max(h_rx_m, 0.0))
                                                 + math.sqrt(max(h_tx_m, 0.0)))


@dataclass(frozen=True)
class LinkBudget:
    """Inputs to the coverage estimate. ALL DEFAULTS ARE ILLUSTRATIVE ASSUMPTIONS."""
    freq_hz: float = 868e6
    emitter_eirp_dbm: float = 14.0       # illustrative: a 25 mW-class sub-GHz radio
    emitter_bandwidth_hz: float = 125e3  # illustrative narrowband telemetry/RC link
    emitter_height_m: float = 120.0      # illustrative drone height above ground
    rx_antenna_gain_dbi: float = 2.15    # a half-wave dipole (textbook value)
    rx_height_m: float = 10.0            # illustrative mast / rooftop
    noise_figure_db: float = 6.0         # illustrative for an RTL-SDR front end
    required_snr_db: float = 10.0        # illustrative detection threshold
    misc_losses_db: float = 2.0          # illustrative cable/connector/polarisation loss


def coverage_estimate(b: LinkBudget, reference_m: float = 6000.0) -> dict:
    """Free-space detection range for budget `b`, plus a check at `reference_m`.

    Returns plain numbers (metres, dB, dBm) so they can go straight to JSON.
    `range_m` is the smaller of the free-space range and the radio horizon,
    because a smooth Earth already blocks anything beyond the horizon.
    """
    sens = sensitivity_dbm(b.emitter_bandwidth_hz, b.noise_figure_db, b.required_snr_db)
    max_loss = b.emitter_eirp_dbm + b.rx_antenna_gain_dbi - b.misc_losses_db - sens
    free_space_m = distance_for_fspl(max_loss, b.freq_hz)
    horizon_m = radio_horizon_m(b.rx_height_m, b.emitter_height_m)
    pr_ref = (b.emitter_eirp_dbm + b.rx_antenna_gain_dbi - b.misc_losses_db
              - fspl_db(reference_m, b.freq_hz))
    return dict(
        inputs=asdict(b),
        sensitivity_dbm=sens,
        max_path_loss_db=max_loss,
        free_space_range_m=free_space_m,
        radio_horizon_m=horizon_m,
        range_m=min(free_space_m, horizon_m),
        limited_by="radio horizon" if horizon_m < free_space_m else "link budget",
        reference_m=reference_m,
        fspl_at_reference_db=fspl_db(reference_m, b.freq_hz),
        received_at_reference_dbm=pr_ref,
        margin_at_reference_db=pr_ref - sens,
        assumptions="free space, no terrain/buildings/foliage, smooth 4/3-Earth horizon, "
                    "assumed emitter; all inputs illustrative",
    )
