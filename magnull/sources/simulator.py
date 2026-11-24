"""Signal simulator: synthetic IQ plus separately returned ground truth.

Every generator returns `(iq, truth)`. Only tests and evaluation code may read
`truth`; detection and feature code must work from `iq` alone (CLAUDE.md rule 1).

SNR convention (P3 onwards): **in-band SNR** = signal power / noise power inside
the emitter's own occupied bandwidth. This is what a detector actually "sees".
The older full-band convention (noise spread over the whole sample rate) made a
narrow burst look ~15 dB easier than its quoted SNR.

All emitter parameters below (hop interval, channels, symbol rate, deviation,
oven sweep) are ILLUSTRATIVE, not taken from any real protocol or product.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------- ground truth

@dataclass(frozen=True)
class TruthBurst:
    """One true transmission: when it was on and where it sat in frequency."""
    start_s: float
    end_s: float
    freq_hz: float          # centre frequency (offset from the receiver centre)
    bandwidth_hz: float     # 99 % occupied bandwidth (see occupied_bandwidth)


@dataclass
class EmitterTruth:
    """Ground truth for one emitter in a scene."""
    label: str
    kind: str                               # "fhss" or "microwave_oven"
    bursts: list[TruthBurst]
    params: dict = field(default_factory=dict)


# ---------------------------------------------------------------- basic signals

def tone(freq_hz, sample_rate, n_samples, snr_db=None):
    """A single complex tone at freq_hz offset from centre, optionally with noise."""
    n = np.arange(n_samples)                        # sample indices 0, 1, 2, ...
    t = n / sample_rate                             # time of each sample in sec..
    iq = np.exp(1j * 2 * np.pi * freq_hz * t)       # point rotating around the unit circle

    if snr_db is not None:                          # snr = signal power / noise power ratio
        noise_power = 10 ** (-snr_db / 10)          # signal power is 1, so this sets the SNR
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(n_samples) + 1j * np.random.randn(n_samples))
        iq += noise

    return iq.astype(np.complex64)                  # what real SDRs deliver


def awgn(n_samples: int, noise_power: float, rng: np.random.Generator) -> np.ndarray:
    """Complex white Gaussian noise with total power `noise_power` (I and Q share it)."""
    scale = np.sqrt(noise_power / 2)
    return (scale * (rng.standard_normal(n_samples)
                     + 1j * rng.standard_normal(n_samples))).astype(np.complex64)


def gfsk(n_samples: int, sample_rate: float, symbol_rate: float, deviation_hz: float,
         bt: float | None, rng: np.random.Generator) -> np.ndarray:
    """Unit-power 2-FSK / GFSK baseband with random symbols.

    Each symbol (+1 or -1) shifts the instantaneous frequency to +/- deviation_hz.
    With `bt` set, the symbol stream is first smoothed by a Gaussian filter whose
    bandwidth-time product is `bt` (that is GFSK); smoothing removes the sharp
    frequency jumps and so narrows the spectrum. `bt=None` gives plain 2-FSK.
    """
    sps = int(round(sample_rate / symbol_rate))             # samples per symbol
    n_sym = n_samples // sps + 2
    symbols = rng.choice([-1.0, 1.0], size=n_sym)
    freq = np.repeat(symbols, sps)                           # NRZ: hold each symbol

    if bt is not None:
        # Gaussian pulse-shaping filter, B = bt * symbol_rate, spanning +/- 2 symbols.
        b = bt * symbol_rate
        t = np.arange(-2 * sps, 2 * sps + 1) / sample_rate
        h = np.exp(-2 * np.pi ** 2 * b ** 2 * t ** 2 / np.log(2))
        freq = np.convolve(freq, h / h.sum(), mode="same")

    freq = deviation_hz * freq[:n_samples]
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate       # integrate frequency
    return np.exp(1j * phase).astype(np.complex64)


def occupied_bandwidth(x: np.ndarray, sample_rate: float, fraction: float = 0.99,
                       fft_size: int = 4096) -> float:
    """Bandwidth containing `fraction` of the power of a clean signal x.

    Averages windowed FFTs (a Welch estimate), then trims (1 - fraction)/2 of the
    power off each edge. This is the usual "99 % occupied bandwidth" definition.
    """
    n_blocks = len(x) // fft_size
    blocks = x[:n_blocks * fft_size].reshape(n_blocks, fft_size) * np.hanning(fft_size)
    psd = np.fft.fftshift(np.mean(np.abs(np.fft.fft(blocks, axis=1)) ** 2, axis=0))
    cdf = np.cumsum(psd) / psd.sum()
    tail = (1 - fraction) / 2
    lo = np.searchsorted(cdf, tail)
    hi = np.searchsorted(cdf, 1 - tail)
    return float((hi - lo + 1) * sample_rate / fft_size)


def carson_bandwidth(deviation_hz: float, symbol_rate: float) -> float:
    """Carson's rule for FM: B = 2 (peak deviation + highest modulating frequency).

    For binary FSK the fastest modulating pattern (+1, -1, +1, ...) is a square
    wave at symbol_rate / 2. Carson is a rough rule; for narrow-deviation GFSK it
    overestimates the true 99 % bandwidth, so it is reported for reference only.
    """
    return 2 * (deviation_hz + symbol_rate / 2)


# ---------------------------------------------------------------- emitters

@dataclass
class FHSSConfig:
    """A frequency-hopping GFSK emitter. All defaults are ILLUSTRATIVE."""
    channels_hz: tuple[float, ...]
    hop_interval_s: float = 5e-3
    duty: float = 0.8                   # fraction of each hop the transmitter is on
    symbol_rate: float = 500e3          # illustrative
    deviation_hz: float = 125e3         # illustrative; modulation index h = 2*dev/Rs = 0.5
    bt: float | None = 0.5              # Gaussian filter; None -> plain 2-FSK
    snr_db: float = 20.0                # in-band SNR
    start_offset_s: float = 0.0
    active_s: tuple[float, float] | None = None   # (on, off) in stream time; None = always
    label: str = "fhss"


@dataclass
class OvenConfig:
    """ILLUSTRATIVE microwave-oven interferer (not a measured oven model).

    A magnetron in a half-wave voltage-doubler supply conducts on one half of
    each mains cycle, so it switches on and off at the mains rate (50 Hz in
    India). While on, its carrier wanders in frequency as the anode voltage
    changes; that is modelled as a sinusoidal sweep plus random-walk jitter, and
    the sweep centre wanders slowly (warm-up / load). All numbers illustrative.
    """
    centre_hz: float = 4e6
    sweep_hz: float = 3e6               # peak-to-peak sweep within one on-period
    wander_hz: float = 1e6              # amplitude of the slow wander of the sweep centre
    wander_period_s: float = 10.0
    jitter_hz: float = 50e3             # rms of the random-walk frequency jitter
    mains_hz: float = 50.0              # India
    on_fraction: float = 0.5            # on for one half-cycle
    snr_db: float = 15.0                # SNR in a 1 MHz reference bandwidth
    reference_bw_hz: float = 1e6
    active_s: tuple[float, float] | None = None
    label: str = "microwave_oven"


@dataclass
class OFDMConfig:
    """ILLUSTRATIVE wideband OFDM burst emitter (a video-downlink-like signal).

    Not a model of any real protocol: random QPSK on the subcarriers inside the
    bandwidth, no cyclic prefix or pilots. It exists to test that a burst much
    wider than the narrowband CFAR guard is still detected as one burst.
    """
    centre_hz: float = 0.0
    bandwidth_hz: float = 10e6
    burst_s: float = 2e-3
    interval_s: float = 10e-3
    snr_db: float = 15.0                # in-band SNR
    n_fft: int = 1024                   # sets the subcarrier spacing: sample_rate / n_fft
    start_offset_s: float = 1e-3
    active_s: tuple[float, float] | None = None
    label: str = "ofdm"


def ofdm(n_samples: int, sample_rate: float, bandwidth_hz: float, n_fft: int,
         rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Unit-power OFDM baseband: random QPSK on the subcarriers inside +/- bandwidth/2.

    Returns (iq, true occupied bandwidth = active subcarriers * spacing).
    """
    spacing = sample_rate / n_fft
    half = int(round(bandwidth_hz / spacing / 2))
    active = np.r_[1:half + 1, -half:0]                      # skip the DC subcarrier
    n_sym = -(-n_samples // n_fft)
    grid = np.zeros((n_sym, n_fft), dtype=np.complex128)
    qpsk = (rng.choice([-1.0, 1.0], (n_sym, active.size))
            + 1j * rng.choice([-1.0, 1.0], (n_sym, active.size))) / np.sqrt(2)
    grid[:, active % n_fft] = qpsk
    x = np.fft.ifft(grid, axis=1).ravel()[:n_samples]
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    return x.astype(np.complex64), float(active.size * spacing)


@lru_cache(maxsize=32)
def _gfsk_obw(sample_rate: float, symbol_rate: float, deviation_hz: float,
              bt: float | None) -> float:
    """True 99 % bandwidth of a GFSK modulation, from a long clean reference (cached)."""
    reference = gfsk(1 << 17, sample_rate, symbol_rate, deviation_hz, bt,
                     np.random.default_rng(12345))
    return float(occupied_bandwidth(reference, sample_rate))


def _active(window: tuple[float, float] | None, t: float) -> bool:
    return window is None or window[0] <= t < window[1]


def _slots(t0: float, t1: float, interval: float, length: float, offset: float):
    """Index k and start time of each on-period [offset + k*interval, +length)
    that overlaps the block [t0, t1)."""
    k = max(0, int(np.floor((t0 - offset - length) / interval)) + 1)
    while offset + k * interval < t1:
        yield k, offset + k * interval
        k += 1


def _place(sig: np.ndarray, base: np.ndarray, start_s: float, t0: float,
           sample_rate: float, amplitude: float, freq_hz: float) -> bool:
    """Add `base`, starting at stream time start_s, into the block starting at t0.
    The part before t0 or after the block end is cut. False if nothing overlaps."""
    i0 = int(round((start_s - t0) * sample_rate))         # < 0 if it began earlier
    lo, hi = max(i0, 0), min(i0 + len(base), len(sig))
    if hi <= lo:
        return False
    t_on = np.arange(lo - i0, hi - i0) / sample_rate
    sig[lo:hi] = amplitude * base[lo - i0:hi - i0] * np.exp(1j * 2 * np.pi * freq_hz * t_on)
    return True


def _fhss(cfg: FHSSConfig, sample_rate: float, n_total: int, noise_psd: float,
          t0: float, pattern: tuple) -> tuple[np.ndarray, EmitterTruth]:
    """Hops on a fixed grid in STREAM time: hop k starts at
    start_offset + k * hop_interval, on a channel drawn from an RNG seeded with
    (pattern, k). So a hop pattern continues seamlessly across blocks."""
    n_hop = int(round(cfg.hop_interval_s * sample_rate))
    n_on = int(round(n_hop * cfg.duty))
    hop_s, dwell_s = n_hop / sample_rate, n_on / sample_rate
    obw = _gfsk_obw(sample_rate, cfg.symbol_rate, cfg.deviation_hz, cfg.bt)
    # Scale unit-power GFSK so that power / (noise PSD * bandwidth) = SNR.
    amplitude = np.sqrt(10 ** (cfg.snr_db / 10) * noise_psd * obw)

    sig = np.zeros(n_total, dtype=np.complex64)
    bursts = []
    t1 = t0 + n_total / sample_rate
    for k, start_s in _slots(t0, t1, hop_s, dwell_s, cfg.start_offset_s):
        if not _active(cfg.active_s, start_s):
            continue
        hop_rng = np.random.default_rng((*pattern, k))
        f = float(hop_rng.choice(cfg.channels_hz))
        base = gfsk(n_on, sample_rate, cfg.symbol_rate, cfg.deviation_hz, cfg.bt, hop_rng)
        if _place(sig, base, start_s, t0, sample_rate, amplitude, f):
            bursts.append(TruthBurst(start_s, start_s + dwell_s, f, obw))

    params = dict(hop_interval_s=hop_s, dwell_s=dwell_s,
                  symbol_rate=cfg.symbol_rate, deviation_hz=cfg.deviation_hz, bt=cfg.bt,
                  occupied_bandwidth_hz=obw,
                  carson_bandwidth_hz=carson_bandwidth(cfg.deviation_hz, cfg.symbol_rate),
                  snr_db=cfg.snr_db, n_channels=len(cfg.channels_hz),
                  channels_hz=tuple(cfg.channels_hz), illustrative=True)
    return sig, EmitterTruth(cfg.label, "fhss", bursts, params)


def _oven(cfg: OvenConfig, sample_rate: float, n_total: int, noise_psd: float,
          rng: np.random.Generator, t0: float) -> tuple[np.ndarray, EmitterTruth]:
    t = t0 + np.arange(n_total) / sample_rate                  # stream time
    period = 1 / cfg.mains_hz
    on_s = cfg.on_fraction * period
    phase_in_cycle = (t % period) / period
    on = phase_in_cycle < cfg.on_fraction
    if cfg.active_s is not None:
        on &= (t >= cfg.active_s[0]) & (t < cfg.active_s[1])

    # Instantaneous frequency: wandering centre + one sweep per on-period + jitter.
    # Half a sine per on-period: the carrier rises by sweep_hz and falls back.
    sweep = cfg.sweep_hz * (np.sin(np.pi * phase_in_cycle / cfg.on_fraction) - 0.5)
    jitter = np.cumsum(rng.standard_normal(n_total))
    jitter *= cfg.jitter_hz / (np.std(jitter) + 1e-12)
    wander = cfg.wander_hz * np.sin(2 * np.pi * t / cfg.wander_period_s)
    freq = cfg.centre_hz + wander + sweep + jitter

    amplitude = np.sqrt(10 ** (cfg.snr_db / 10) * noise_psd * cfg.reference_bw_hz)
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    sig = (amplitude * on * np.exp(1j * phase)).astype(np.complex64)

    bursts = []
    for _k, start in _slots(t[0], t[-1], period, on_s, 0.0):
        idx = (t >= start) & (t < start + on_s) & on
        if idx.any():
            lo, hi = freq[idx].min(), freq[idx].max()
            bursts.append(TruthBurst(float(start), float(start + on_s),
                                     float((lo + hi) / 2), float(hi - lo)))

    params = dict(mains_hz=cfg.mains_hz, on_fraction=cfg.on_fraction, hop_interval_s=period,
                  dwell_s=on_s, sweep_hz=cfg.sweep_hz, snr_db=cfg.snr_db, illustrative=True)
    return sig, EmitterTruth(cfg.label, "microwave_oven", bursts, params)


def _ofdm(cfg: OFDMConfig, sample_rate: float, n_total: int, noise_psd: float,
          t0: float, pattern: tuple) -> tuple[np.ndarray, EmitterTruth]:
    n_on = int(round(cfg.burst_s * sample_rate))
    sig = np.zeros(n_total, dtype=np.complex64)
    bursts = []
    obw = cfg.bandwidth_hz
    t1 = t0 + n_total / sample_rate
    for k, start_s in _slots(t0, t1, cfg.interval_s, cfg.burst_s, cfg.start_offset_s):
        if not _active(cfg.active_s, start_s):
            continue
        base, obw = ofdm(n_on, sample_rate, cfg.bandwidth_hz, cfg.n_fft,
                         np.random.default_rng((*pattern, k)))
        amplitude = np.sqrt(10 ** (cfg.snr_db / 10) * noise_psd * obw)
        if _place(sig, base, start_s, t0, sample_rate, amplitude, cfg.centre_hz):
            bursts.append(TruthBurst(start_s, start_s + cfg.burst_s, cfg.centre_hz, obw))
    params = dict(hop_interval_s=cfg.interval_s, dwell_s=cfg.burst_s,
                  occupied_bandwidth_hz=obw, snr_db=cfg.snr_db, illustrative=True)
    return sig, EmitterTruth(cfg.label, "ofdm", bursts, params)


def scene(sample_rate: float, duration_s: float, emitters: list,
          noise_power: float = 1.0, seed: int = 0, t0_s: float = 0.0,
          pattern_seed: int | None = None) -> tuple[np.ndarray, list[EmitterTruth]]:
    """Sum several emitters over one shared noise floor.

    `noise_power` is the total noise power across the full sample rate, so the
    noise power spectral density is noise_power / sample_rate. Each emitter's
    amplitude is set from its own in-band SNR against that density.

    Streaming: `t0_s` is the stream time of the first sample. Hop/burst timing
    and channel choices depend only on stream time and `pattern_seed` (default:
    `seed`), so consecutive blocks generated with the same pattern seed continue
    each emitter's pattern; `seed` drives the noise. Truth times are stream time.
    Returns (iq, truths) with one EmitterTruth per emitter, in input order.
    """
    rng = np.random.default_rng(seed)
    pattern_seed = seed if pattern_seed is None else pattern_seed
    n_total = int(round(duration_s * sample_rate))
    noise_psd = noise_power / sample_rate
    iq = awgn(n_total, noise_power, rng)
    truths = []
    for i, cfg in enumerate(emitters):
        pattern = (pattern_seed, i)
        if isinstance(cfg, FHSSConfig):
            sig, truth = _fhss(cfg, sample_rate, n_total, noise_psd, t0_s, pattern)
        elif isinstance(cfg, OvenConfig):
            sig, truth = _oven(cfg, sample_rate, n_total, noise_psd, rng, t0_s)
        elif isinstance(cfg, OFDMConfig):
            sig, truth = _ofdm(cfg, sample_rate, n_total, noise_psd, t0_s, pattern)
        else:
            raise TypeError(f"unknown emitter config {type(cfg).__name__}")
        iq += sig
        truths.append(truth)
    return iq, truths


def hopping_signal(sample_rate, duration_s, hop_interval_s, channels_hz,
                   duty=0.8, snr_db=20, seed=0, **modulation):
    """Single GFSK frequency hopper in noise (convenience wrapper around `scene`).

    Returns (iq, hops): `hops` is the ground truth, a list of TruthBurst.
    `modulation` passes symbol_rate / deviation_hz / bt through to FHSSConfig.
    """
    cfg = FHSSConfig(channels_hz=tuple(channels_hz), hop_interval_s=hop_interval_s,
                     duty=duty, snr_db=snr_db, **modulation)
    iq, truths = scene(sample_rate, duration_s, [cfg], seed=seed)
    return iq, truths[0].bursts
