"""How well does the pipeline cope with 1, 5 and many simulated drones?

    python -m scripts.scene_sizes [--seconds 1.0] [--snr 10]

For each console preset (magnull.sources.demo.SCENES) this runs the same
detection + tracking code as the API on the demo scene and prints, from
magnull.eval: confirmed contacts, association purity and completeness, hop
interval error per matched hopper, and the processing cost per 50 ms block
(which sets how smoothly the live stream can run: 20 frames per block at 10 Hz
leave 2 s of wall time per block).
"""

import argparse
import time

from magnull.eval.match import association_scores
from magnull.eval.run import run_scene
from magnull.sources.demo import SCENES, demo_scene
from magnull.sources.simulated import SimulatorSource


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--snr", type=float, default=None, help="override every emitter's SNR (dB)")
    args = ap.parse_args()
    for name, n in SCENES.items():
        src = SimulatorSource(demo=demo_scene(seed=0, snr_db=args.snr, n_drones=n))
        t0 = time.perf_counter()
        res = run_scene(src, args.seconds)
        per_block = (time.perf_counter() - t0) / (args.seconds / 0.05)
        tr = res.tracker
        ids = [c.id for c in tr.active if c.state != "TENTATIVE"] + [c.id for c in tr.lost]
        snaps = [s for s in tr.snapshots(res.duration_s) if s["id"] in ids]
        matches = res.evaluator.matches(snaps, src.truth_params())
        sc = association_scores(res.evaluator, ids)
        hops = [m for m in matches if (m["truth_emitter_id"] or "").startswith("hopper")]
        errs = [m["hop_interval_error"] for m in hops if m["hop_interval_error"] is not None]
        matched = {m["truth_emitter_id"] for m in hops}
        print(f"scene {name:>4}: {n} drones + oven | confirmed contacts {len(ids)} | "
              f"drones matched {len(matched)}/{n} | purity {sc['purity']:.3f} | "
              f"completeness {sc['completeness']:.3f} | worst hop-interval error "
              f"{max(errs) if errs else float('nan'):.1%} | {per_block:.2f} s per 50 ms block")


if __name__ == "__main__":
    main()
