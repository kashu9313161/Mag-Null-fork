"""Before/after check of the tracker's channel-band gate term (P7).

    python -m scripts.gate_band_check

Runs the 5-drone demo scene (seed 0, 4 s) through detection + tracking twice:
band term OFF (P6 behaviour) and ON (P7). For every contact with >= 10 bursts it
prints the frequency span, the 10-90 % band, how many of its bursts lie more
than 3 MHz outside that band ("far-off"), and its purity against simulator
truth (evaluation code: the only place truth is read).
"""

from dataclasses import replace

import numpy as np

from magnull.eval.run import run_scene
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.tracking.contacts import TrackerParams


def run(params: TrackerParams) -> tuple[int, list[str]]:
    src = SimulatorSource(sample_rate_hz=20e6, seed=0, demo=demo_scene(seed=0, n_drones=5))
    res = run_scene(src, 4.0, params=params)
    by: dict[str, list] = {}
    for b, cid in res.pairs:
        by.setdefault(res.tracker.resolve(cid), []).append(b)
    purity = {m["contact_id"]: (m["truth_emitter_id"], m["purity"])
              for m in res.evaluator.matches(res.tracker.snapshots(res.duration_s), src.truth_params())}
    total, lines = 0, []
    for cid, bs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(bs) < 10:
            continue
        f = np.array([b.freq_hz for b in bs]) / 1e6
        lo, hi = np.percentile(f, [10, 90])
        far = int(np.sum((f < lo - 3) | (f > hi + 3)))
        total += far
        em, pur = purity.get(cid, (None, None))
        lines.append(f"  {cid} {len(bs):5d} bursts  span {f.max() - f.min():5.1f} MHz  "
                     f"10-90 % {lo:6.2f}..{hi:6.2f} MHz  far-off {far:3d}  "
                     f"truth {em} purity {'-' if pur is None else f'{pur:.3f}'}")
    return total, lines


def main() -> None:
    on = TrackerParams()
    off = replace(on, band_min_bursts=10 ** 9)          # band term never applies
    for name, params in (("BEFORE (band term off)", off), ("AFTER (band term on)", on)):
        total, lines = run(params)
        print(f"{name}: {total} far-off bursts in contacts with >= 10 bursts")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
