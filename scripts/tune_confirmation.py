"""Tune the tracker's M-of-N confirmation rule against random stray bursts.

    python -m scripts.tune_confirmation

Real RF has impulsive interference that CFAR rightly reports as bursts (a
switch, a spark, a one-off packet). This feeds 60 s of random, unrelated bursts
(Poisson arrivals; bandwidth, duration and SNR drawn at random over wide ranges)
straight into the Tracker and counts how many contacts each rule CONFIRMS. Every
one of them is spurious. It also reports how quickly each rule confirms the two
demo hoppers and the oven (stream time of their new_confirmed alerts).

The numbers recorded in magnull/tracking/contacts.py come from this script.
"""

import numpy as np

from magnull.eval.run import run_scene
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.tracking.contacts import Tracker, TrackerParams
from magnull.tracking.profile import TrackedBurst

RULES = {"2-of-3": TrackerParams(confirm_m=2, confirm_n=3),
         "3-of-4": TrackerParams(confirm_m=3, confirm_n=4),
         "4-of-5": TrackerParams(confirm_m=4, confirm_n=5)}


def stray_bursts(rate_hz: float, seconds: float, rng) -> list[TrackedBurst]:
    t, out = 0.0, []
    while t < seconds:
        t += rng.exponential(1 / rate_hz)
        dur = np.exp(rng.uniform(np.log(1e-4), np.log(5e-3)))
        out.append(TrackedBurst(t, t + dur, rng.uniform(-10e6, 10e6),
                                np.exp(rng.uniform(np.log(2e4), np.log(2e6))),
                                rng.uniform(6, 20), 0.0, 1e4))
    return out


def confirmed_count(bursts: list[TrackedBurst], params: TrackerParams, seconds: float,
                    step: float = 0.0025) -> int:
    tr, ids, i = Tracker(params), set(), 0
    for k in range(int(seconds / step)):
        hi = (k + 1) * step
        batch = []
        while i < len(bursts) and bursts[i].start_s < hi:
            batch.append(bursts[i])
            i += 1
        _, alerts = tr.update(batch, hi)
        ids |= {a.contact_id for a in alerts if a.type == "new_confirmed"}
    return len(ids)


def main() -> None:
    rng = np.random.default_rng(5)
    print("Spurious confirmed contacts in 60 s of random stray bursts:")
    for rate in (5, 20, 50):
        bursts = stray_bursts(rate, 60, rng)
        counts = {name: confirmed_count(bursts, p, 60) for name, p in RULES.items()}
        print(f"  {rate:>3} strays/s: {counts}")
    print("Confirmation time of the demo emitters (10 dB, stream seconds):")
    for name, p in RULES.items():
        res = run_scene(SimulatorSource(demo=demo_scene(seed=0, snr_db=10)), 0.15, params=p)
        print(f"  {name}: {[(a.contact_id, round(a.t_s, 3)) for a in res.alerts if a.type == 'new_confirmed']}")


if __name__ == "__main__":
    main()
