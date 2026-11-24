"""RTL-SDR dongle as a SignalSource. RECEIVE ONLY.

An RTL-SDR is a cheap USB DVB-T TV stick (Realtek RTL2832U demodulator + a tuner
chip, usually Rafael Micro R820T/R820T2/R828D) that can hand raw 8-bit IQ to the
PC. This module only reads samples and sets receiving parameters (centre
frequency, sample rate, gain). There is no transmit path on this hardware and
none in this code.

Practical limits (APPROXIMATE -- depend on the tuner chip and the dongle):
  * Tuning range ~24 MHz to ~1766 MHz for R820T/R820T2.
    Source: osmocom rtl-sdr wiki, "Specifications" tuner table,
    https://osmocom.org/projects/rtl-sdr/wiki
  * Sample rate: librtlsdr accepts 225 001-300 000 Hz and 900 001-3 200 000 Hz
    (checked in `rtlsdr_set_sample_rate` in librtlsdr's librtlsdr.c). Above about
    2.4 MS/s many USB hosts drop samples; the osmocom wiki recommends staying at
    or below 2.4 MS/s. We default to 2.4 MS/s.
  * Consequence: 2.4 GHz and 5.8 GHz drone control/video links are OUT OF RANGE.
    With this dongle we can only watch sub-GHz bands such as the 433 / 868 /
    915 MHz ISM/SRD bands, which some long-range RC and telemetry links use.

Windows setup (see README): install the WinUSB driver for the dongle with Zadig,
and `pip install "pyrtlsdr[lib]"` which bundles the librtlsdr DLLs.
"""

import threading

import numpy as np

from magnull.sources.base import (SignalSource, SourceError, SourceUnavailable,
                                  TuningLimits, cu8_to_complex64)

MIN_FREQ_HZ = 24e6            # approximate, R820T (osmocom wiki)
MAX_FREQ_HZ = 1766e6          # approximate, R820T (osmocom wiki)
DEFAULT_RATE_HZ = 2.4e6       # highest commonly stable rate (osmocom wiki)
VALID_RATE_RANGES = ((225_001, 300_000), (900_001, 3_200_000))   # librtlsdr.c

# Suggested tuning presets. The CENTRE frequencies are ILLUSTRATIVE picks inside
# each band; with 2.4 MS/s the view spans only +/-1.2 MHz around the centre, so a
# whole band does not fit. Band edges are cited where a source is given; band use
# differs by country (India is ITU Region 3) -- check the local regulator.
PRESETS = [
    dict(name="FM broadcast (sanity check)", centre_freq_hz=98.0e6,
         band="87.5-108 MHz broadcasting", source="ITU Radio Regulations Art. 5 table",
         note="Always busy: use it to confirm the dongle and antenna work."),
    dict(name="433 MHz ISM", centre_freq_hz=433.92e6,
         band="433.05-434.79 MHz", source="ITU RR No. 5.138 (ISM, Region 1)",
         note="Remote controls, sensors, some RC/telemetry links."),
    dict(name="868 MHz SRD", centre_freq_hz=868.0e6,
         band="863-870 MHz", source="ETSI EN 300 220 (Europe SRD)",
         note="Long-range RC links (e.g. 868 MHz modes) and LoRa use this region; "
              "India's licence-exempt sub-band near 865-867 MHz is unverified here."),
    dict(name="915 MHz ISM", centre_freq_hz=915.0e6,
         band="902-928 MHz", source="ITU RR No. 5.150 (ISM, Region 2)",
         note="Americas ISM band; long-range RC and telemetry radios."),
]

SETUP_HINT = ("Windows: plug the dongle in, run Zadig, choose 'Bulk-In, Interface (Interface 0)' "
              "and install the WinUSB driver; close other SDR programs (SDR#, SDR++) that may "
              "hold the device. See README 'Live RF with an RTL-SDR'.")


def _load_driver():
    """Import pyrtlsdr lazily and return (RtlSdr class, device_count function).

    Kept separate so tests can replace it with a fake and so the rest of MAG_NULL
    works on machines without the library or the DLL.
    """
    try:
        from rtlsdr import RtlSdr                         # noqa: PLC0415
        from rtlsdr.librtlsdr import librtlsdr            # noqa: PLC0415
    except ImportError as e:   # pyrtlsdr missing, or it could not load librtlsdr.dll
        raise SourceUnavailable(
            f"RTL-SDR library not available ({e}). Install it with "
            f"pip install \"pyrtlsdr[lib]\" (bundles librtlsdr on Windows).") from e
    return RtlSdr, librtlsdr.rtlsdr_get_device_count


def check_rate(sample_rate_hz: float) -> None:
    if not any(lo <= sample_rate_hz <= hi for lo, hi in VALID_RATE_RANGES):
        raise SourceError(f"sample rate {sample_rate_hz:.0f} Hz not supported by librtlsdr; "
                          f"use 0.225-0.3 MS/s or 0.9-3.2 MS/s (<= 2.4 MS/s is safest)")


def check_freq(centre_freq_hz: float) -> None:
    if not MIN_FREQ_HZ <= centre_freq_hz <= MAX_FREQ_HZ:
        raise SourceError(f"{centre_freq_hz / 1e6:.3f} MHz is outside the approximate "
                          f"R820T range {MIN_FREQ_HZ / 1e6:.0f}-{MAX_FREQ_HZ / 1e6:.0f} MHz")


class RtlSdrSource(SignalSource):
    kind = "rtlsdr"
    realtime = True               # read() waits for the hardware

    def __init__(self, centre_freq_hz: float = 433.92e6, sample_rate_hz: float = DEFAULT_RATE_HZ,
                 gain_db: float | None = None, device_index: int = 0):
        check_freq(centre_freq_hz)
        check_rate(sample_rate_hz)
        RtlSdr, device_count = _load_driver()
        if device_count() == 0:
            raise SourceUnavailable("No RTL-SDR found on USB. " + SETUP_HINT)
        try:
            self._sdr = RtlSdr(device_index)
        except OSError as e:     # pyrtlsdr raises LibUSBError (an IOError) on open failure
            raise SourceUnavailable(f"RTL-SDR found but could not be opened ({e}). "
                                    + SETUP_HINT) from e
        self._lock = threading.Lock()   # read() runs on a worker thread, tune() on the API's
        try:
            self._sdr.sample_rate = sample_rate_hz
            self._sdr.center_freq = centre_freq_hz
            self.sample_rate_hz = float(self._sdr.sample_rate)
            self.centre_freq_hz = float(self._sdr.center_freq)
            self._gains = tuple(float(g) for g in getattr(self._sdr, "valid_gains_db", []))
            self._gain: float | None = None
            self.set_gain(gain_db)
        except OSError as e:
            self.close()
            raise SourceUnavailable(f"RTL-SDR opened but setup failed ({e})") from e

    # ---- reading
    def read(self, n_samples: int) -> np.ndarray:
        with self._lock:
            try:
                raw = self._sdr.read_bytes(2 * n_samples)
            except OSError as e:
                raise SourceError(f"RTL-SDR read failed ({e}); was it unplugged?") from e
        return cu8_to_complex64(np.frombuffer(raw, dtype=np.uint8, count=2 * n_samples))

    def close(self) -> None:
        sdr, self._sdr = getattr(self, "_sdr", None), None
        if sdr is not None:
            try:
                sdr.close()
            except OSError:
                pass

    # ---- receiving controls
    @property
    def limits(self) -> TuningLimits:
        return TuningLimits(MIN_FREQ_HZ, MAX_FREQ_HZ, self._gains,
                            note="approximate R820T range; 2.4/5.8 GHz drone links "
                                 "are out of reach of an RTL-SDR")

    @property
    def gain_db(self) -> float | None:
        return self._gain

    def tune(self, centre_freq_hz: float) -> None:
        check_freq(centre_freq_hz)
        with self._lock:
            self._sdr.center_freq = centre_freq_hz
            self.centre_freq_hz = float(self._sdr.center_freq)

    def set_gain(self, gain_db: float | None) -> None:
        """None = tuner AGC ('auto'); a number snaps to the nearest valid gain."""
        with self._lock:
            if gain_db is None:
                self._sdr.gain = "auto"
                self._gain = None
            else:
                if self._gains:
                    gain_db = min(self._gains, key=lambda g: abs(g - gain_db))
                self._sdr.gain = gain_db
                self._gain = float(gain_db)

    def describe(self) -> str:
        gain = "auto" if self._gain is None else f"{self._gain:.1f} dB"
        return (f"RTL-SDR @ {self.centre_freq_hz / 1e6:.3f} MHz, "
                f"{self.sample_rate_hz / 1e6:.2f} MS/s, gain {gain}")
