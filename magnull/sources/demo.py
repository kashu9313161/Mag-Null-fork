"""The seeded P5 demo scene: two illustrative hoppers + one illustrative oven.

Every parameter here is ILLUSTRATIVE (CLAUDE.md rule 5): no real protocol or
product is modelled. The two hoppers are made deliberately different in the
quantities the tracker can measure (bandwidth, dwell, hop interval), and they sit
in separate sub-bands, as two independent links usually would.

  hopper-A  ~0.51 MHz wide GFSK, 5 ms hops, 4.0 ms dwell, 6 channels at -9.5..-4.5 MHz
  hopper-B  ~0.13 MHz wide GFSK, 3 ms hops, 1.8 ms dwell, 11 channels at +4.5..+9.5 MHz
  oven      ~3 MHz sweep around 0 Hz, on for half of each 20 ms mains cycle

Truth trajectories (map positions over STREAM time) belong to the scene's ground
truth: the RF has no propagation model, so position does not affect the IQ.
Only `magnull.eval` and tests may read them (CLAUDE.md rule 10).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from magnull.sources.simulator import FHSSConfig, OvenConfig

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Trajectory:
    """A simple closed path around the sensor, in local east/north metres.

    kind: "figure8" (east = r sin w, north = r sin w cos w), "circle", or "fixed".
    """
    kind: str
    radius_m: float = 0.0
    period_s: float = 1.0
    phase: float = 0.0
    east_m: float = 0.0             # centre offset from the sensor
    north_m: float = 0.0
    alt_agl_m: float = 100.0

    def position(self, t_s: float, lat: float, lon: float, alt_m: float) -> tuple[float, float, float]:
        """(lat, lon, alt_m) at stream time t_s. Flat-earth offsets: fine over km."""
        w = 2 * math.pi * t_s / self.period_s + self.phase
        if self.kind == "figure8":
            east, north = self.radius_m * math.sin(w), self.radius_m * math.sin(w) * math.cos(w)
        elif self.kind == "circle":
            east, north = self.radius_m * math.sin(w), self.radius_m * math.cos(w)
        else:
            east = north = 0.0
        east += self.east_m
        north += self.north_m
        return (lat + math.degrees(north / EARTH_RADIUS_M),
                lon + math.degrees(east / (EARTH_RADIUS_M * math.cos(math.radians(lat)))),
                alt_m + self.alt_agl_m)


@dataclass
class DemoScene:
    sample_rate_hz: float
    emitters: list
    trajectories: dict[str, Trajectory] = field(default_factory=dict)
    pattern_seed: int = 0


# Drone-count presets offered in the console. "many" (10) is ILLUSTRATIVE: the most
# the live stream can simulate within its time budget (scripts/scene_sizes.py); their
# sub-bands overlap, so hops collide and the tracker visibly struggles.
SCENES = {"1": 1, "5": 5, "many": 10}

# ILLUSTRATIVE parameters for hoppers C, D, ... (A and B are defined in demo_scene).
# Columns: symbol rate (deviation = rate / 4, so modulation index 0.5; occupied
# bandwidth ~1.05 x rate), hop interval, duty, in-band SNR.
# Designed so that each drone's (bandwidth, dwell) fingerprint differs from every
# other drone's by at least ~1.6x in bandwidth or dwell; the tracker associates on
# exactly those two measurements, plus hop timing. Dwell = hop interval x duty.
#   A 0.51 MHz 4.0 ms | B 0.13 MHz 1.8 ms   (in demo_scene)
_EXTRA_HOPPERS = [
    (250e3, 10e-3, 0.60, 13),     # C 0.26 MHz 6.0 ms
    (62.5e3, 4.0e-3, 0.20, 14),   # D 0.07 MHz 0.8 ms
    (375e3, 2.5e-3, 0.40, 13),    # E 0.39 MHz 1.0 ms
    (187.5e3, 6.0e-3, 0.50, 14),  # F 0.20 MHz 3.0 ms
    (500e3, 8.0e-3, 0.25, 13),    # G 0.51 MHz 2.0 ms
    (125e3, 9.0e-3, 0.55, 14),    # H 0.13 MHz 5.0 ms
    (250e3, 3.5e-3, 0.35, 12),    # I 0.26 MHz 1.2 ms
    (62.5e3, 11e-3, 0.32, 15),    # J 0.07 MHz 3.5 ms
    (375e3, 12e-3, 0.58, 13),     # K 0.39 MHz 7.0 ms
    (187.5e3, 2.0e-3, 0.30, 14),  # L 0.20 MHz 0.6 ms
]


def _hopper(i: int, rng: np.random.Generator) -> tuple[FHSSConfig, Trajectory]:
    """Hopper number i (0 = A, 1 = B, 2 = C, ...) and its truth trajectory."""
    label = f"hopper-{chr(ord('A') + i)}"
    if i == 0:
        cfg = FHSSConfig(channels_hz=tuple(np.linspace(-9.5e6, -4.5e6, 6)), hop_interval_s=5e-3,
                         duty=0.8, symbol_rate=500e3, deviation_hz=125e3, snr_db=15, label=label)
        return cfg, Trajectory("figure8", radius_m=1500, period_s=240, alt_agl_m=120)
    if i == 1:
        cfg = FHSSConfig(channels_hz=tuple(np.linspace(4.5e6, 9.5e6, 11)), hop_interval_s=3e-3,
                         duty=0.6, symbol_rate=125e3, deviation_hz=31.25e3, snr_db=12,
                         start_offset_s=0.4e-3, label=label)
        return cfg, Trajectory("circle", radius_m=2500, period_s=600, phase=1.0, alt_agl_m=80)
    rate, hop, duty, snr = _EXTRA_HOPPERS[i - 2]
    side = -1 if i % 2 == 0 else 1                   # alternate halves of the band
    lo = rng.uniform(2.5e6, 5.0e6)                   # keep clear of the oven near 0 Hz
    hi = rng.uniform(lo + 3e6, 9.6e6)
    n_ch = int(rng.integers(5, 12))
    chans = side * np.linspace(lo, hi, n_ch)
    cfg = FHSSConfig(channels_hz=tuple(np.sort(chans)), hop_interval_s=hop, duty=duty,
                     symbol_rate=rate, deviation_hz=rate / 4, snr_db=snr,
                     start_offset_s=float(rng.uniform(0, hop)), label=label)
    traj = Trajectory("figure8" if i % 2 else "circle", radius_m=float(rng.uniform(800, 3500)),
                      period_s=float(rng.uniform(200, 700)), phase=float(rng.uniform(0, 6.28)),
                      alt_agl_m=float(rng.uniform(40, 120)))
    return cfg, traj


def demo_scene(seed: int = 0, snr_db: float | None = None, sample_rate_hz: float = 20e6,
               include_oven: bool = True, n_drones: int = 2) -> DemoScene:
    """The reproducible demo scene: `n_drones` hoppers (A, B, C, ...) plus the oven.

    `n_drones=2` is the classic P5 test scene. `snr_db` overrides every emitter's
    in-band SNR. Hoppers beyond A and B get seeded, illustrative channel sets.
    """
    if not 1 <= n_drones <= 2 + len(_EXTRA_HOPPERS):
        raise ValueError(f"n_drones must be 1..{2 + len(_EXTRA_HOPPERS)}")
    rng = np.random.default_rng((seed, 99))
    emitters, trajectories = [], {}
    for i in range(n_drones):
        cfg, traj = _hopper(i, rng)
        emitters.append(cfg)
        trajectories[cfg.label] = traj
    if include_oven:
        emitters.append(OvenConfig(centre_hz=0.0, sweep_hz=3e6, wander_hz=0.5e6, snr_db=15,
                                   label="oven"))
        trajectories["oven"] = Trajectory("fixed", east_m=600, north_m=300, alt_agl_m=5)
    if snr_db is not None:
        for e in emitters:
            e.snr_db = snr_db
    return DemoScene(sample_rate_hz, emitters, trajectories, pattern_seed=seed)
