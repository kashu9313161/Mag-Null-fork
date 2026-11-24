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


def demo_scene(seed: int = 0, snr_db: float | None = None, sample_rate_hz: float = 20e6,
               include_oven: bool = True) -> DemoScene:
    """The reproducible demo scene. `snr_db` overrides every emitter's in-band SNR."""
    a = FHSSConfig(channels_hz=tuple(np.linspace(-9.5e6, -4.5e6, 6)), hop_interval_s=5e-3,
                   duty=0.8, symbol_rate=500e3, deviation_hz=125e3, snr_db=15,
                   label="hopper-A")
    b = FHSSConfig(channels_hz=tuple(np.linspace(4.5e6, 9.5e6, 11)), hop_interval_s=3e-3,
                   duty=0.6, symbol_rate=125e3, deviation_hz=31.25e3, snr_db=12,
                   start_offset_s=0.4e-3, label="hopper-B")
    oven = OvenConfig(centre_hz=0.0, sweep_hz=3e6, wander_hz=0.5e6, snr_db=15, label="oven")
    emitters = [a, b] + ([oven] if include_oven else [])
    if snr_db is not None:
        for e in emitters:
            e.snr_db = snr_db
    trajectories = {
        "hopper-A": Trajectory("figure8", radius_m=1500, period_s=240, alt_agl_m=120),
        "hopper-B": Trajectory("circle", radius_m=2500, period_s=600, phase=1.0, alt_agl_m=80),
        "oven": Trajectory("fixed", east_m=600, north_m=300, alt_agl_m=5),
    }
    return DemoScene(sample_rate_hz, emitters,
                     {k: v for k, v in trajectories.items() if any(e.label == k for e in emitters)},
                     pattern_seed=seed)
