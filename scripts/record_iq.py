"""Record IQ to a .cu8 file for later replay (RECEIVE ONLY).

    python -m scripts.record_iq --freq 433.92e6 --seconds 10 data/capture_433.cu8
    python -m scripts.record_iq --simulate --seconds 5 data/sim_hops.cu8

With an RTL-SDR attached it records raw 8-bit IQ (the dongle's native format).
With --simulate it writes an ILLUSTRATIVE simulated sub-GHz hopper scene in the
same format instead, so the Live RF page can be tried without hardware.
Replay it from the Live RF page (Replay file) or with
MAGNULL_SOURCE=replay MAGNULL_REPLAY_PATH=<name relative to data/>.
.cu8 has no header: note the sample rate and centre frequency you used.
"""

import argparse
from pathlib import Path

import numpy as np

from magnull.sources.replay import write_cu8
from magnull.sources.rtlsdr_source import RtlSdrSource
from magnull.sources.simulator import hopping_signal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--freq", type=float, default=433.92e6, help="centre frequency, Hz")
    ap.add_argument("--rate", type=float, default=2.4e6, help="sample rate, S/s")
    ap.add_argument("--gain", type=float, default=None, help="dB; omit for auto")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--simulate", action="store_true", help="write a simulated scene instead")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.simulate:
        # Illustrative narrowband hopper (not any real protocol), scaled into 8 bits.
        iq, _truth = hopping_signal(args.rate, args.seconds, hop_interval_s=20e-3,
                                    channels_hz=np.linspace(-900e3, 900e3, 8), duty=0.5,
                                    snr_db=18, symbol_rate=50e3, deviation_hz=12.5e3, seed=1)
        write_cu8(args.out, iq / (4 * np.std(iq)))
    else:
        src = RtlSdrSource(centre_freq_hz=args.freq, sample_rate_hz=args.rate, gain_db=args.gain)
        try:
            chunk = int(args.rate / 4)
            with open(args.out, "wb") as f:
                for _ in range(int(args.seconds * 4)):
                    iq = src.read(chunk)
                    write_cu8(f, iq)
        finally:
            src.close()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB), "
          f"rate {args.rate:.0f} S/s, centre {args.freq:.0f} Hz")


if __name__ == "__main__":
    main()
