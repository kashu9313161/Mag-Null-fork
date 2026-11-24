"""Spectrogram of the demo scene with detected bursts boxed and coloured by contact.

    python -m scripts.plot_contacts                 # 0.3 s at 10 dB, saves contacts.png
    python -m scripts.plot_contacts --seconds 1 --snr 6 --out data/contacts.png
    python -m scripts.plot_contacts --stats         # also print per-contact feature scatter

Colours come from the TRACKER's contact IDs (no truth involved). The legend adds
each contact's measured waveform type and, separately and labelled as such, the
simulator emitter it was matched to by magnull.eval.
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from magnull.eval.match import association_scores
from magnull.eval.run import run_scene
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.3)
    ap.add_argument("--snr", type=float, default=10.0, help="in-band SNR for every emitter, dB")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="contacts.png")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    src = SimulatorSource(demo=demo_scene(seed=args.seed, snr_db=args.snr))
    res = run_scene(src, args.seconds, keep_blocks=True)
    snaps = {s["id"]: s for s in res.tracker.snapshots(res.duration_s)}
    snaps.update({c.id: res.tracker.snapshot(c, res.duration_s) for c in res.tracker.lost})
    matches = {m["contact_id"]: m for m in res.evaluator.matches(list(snaps.values()),
                                                                  src.truth_params())}

    power_db = np.concatenate([b.power_db for b in res.blocks])
    times = np.concatenate([b.times_s for b in res.blocks])
    freqs = res.blocks[0].freqs_hz
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(power_db.T, origin="lower", aspect="auto", cmap="gray",
              extent=[times[0] * 1e3, times[-1] * 1e3, freqs[0] / 1e6, freqs[-1] / 1e6],
              vmin=np.percentile(power_db, 5), vmax=np.percentile(power_db, 99.9))

    ids = sorted({cid for _, cid in res.pairs})
    palette = plt.get_cmap("tab10")
    colour = {cid: palette(i % 10) for i, cid in enumerate(ids)}
    by_contact = defaultdict(list)
    for b, cid in res.pairs:
        by_contact[cid].append(b)
    for cid, bursts in by_contact.items():
        confirmed = cid in snaps and snaps[cid]["state"] != "TENTATIVE"
        for b in bursts:
            ax.add_patch(Rectangle((b.start_s * 1e3, (b.freq_hz - b.bandwidth_hz / 2) / 1e6),
                                   b.duration_s * 1e3, b.bandwidth_hz / 1e6, fill=False,
                                   lw=1.2 if confirmed else 0.6, ls="-" if confirmed else ":",
                                   ec=colour[cid]))
        if confirmed:
            s, m = snaps[cid], matches.get(cid, {})
            ax.plot([], [], color=colour[cid], lw=3,
                    label=f"{cid} {s['state']} {s['waveform_type']} ({len(bursts)} bursts)"
                          f" | eval: {m.get('truth_emitter_id')}")
    sc = association_scores(res.evaluator, [c for c in snaps if snaps[c]["state"] != "TENTATIVE"])
    ax.set_title(f"Demo scene, {args.snr:.0f} dB in-band SNR: bursts coloured by tracker contact "
                 f"(dotted = never confirmed). Eval purity {sc['purity']:.3f}, "
                 f"completeness {sc['completeness']:.3f}", fontsize=10)
    ax.set_xlim(times[0] * 1e3, times[-1] * 1e3)
    ax.set_xlabel("stream time (ms)")
    ax.set_ylabel("frequency offset (MHz)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")

    if args.stats:
        print("Per-contact burst-to-burst scatter (std of ln bandwidth, ln duration, SNR dB):")
        for cid, bursts in by_contact.items():
            if len(bursts) < 8:
                continue
            bw = np.log([b.bandwidth_hz for b in bursts])
            du = np.log([b.duration_s for b in bursts])
            sn = [b.snr_db for b in bursts]
            print(f"  {cid}: n={len(bursts)}  ln-bw {np.std(bw):.3f}  ln-dur {np.std(du):.3f}  "
                  f"snr {np.std(sn):.2f} dB")


if __name__ == "__main__":
    main()
