"""Signal sources: replay round-trip, simulator adapter, RTL-SDR against a fake driver.

No hardware is needed: the RTL-SDR tests replace pyrtlsdr with a fake object.
"""

import numpy as np
import pytest

from magnull.dsp.detect import detect_bursts
from magnull.sources import SourceError, SourceUnavailable
from magnull.sources import rtlsdr_source
from magnull.sources.base import cu8_to_complex64
from magnull.sources.replay import FileReplaySource, write_cu8
from magnull.sources.rtlsdr_source import RtlSdrSource
from magnull.sources.simulated import SimulatorSource
from magnull.sources.simulator import hopping_signal

# ------------------------------------------------------------------ base helpers


def test_cu8_conversion_centres_codes_on_zero():
    raw = np.array([0, 255, 127, 128, 255, 0], dtype=np.uint8)
    iq = cu8_to_complex64(raw)
    assert iq.dtype == np.complex64 and len(iq) == 3
    assert iq[0] == pytest.approx(-1 + 1j, abs=1e-6)
    assert abs(iq[1]) < 0.01                       # 127/128 straddle the 127.5 midpoint
    assert iq[2] == pytest.approx(1 - 1j, abs=1e-6)


# ------------------------------------------------------------------ replay


@pytest.fixture
def cu8_file(tmp_path):
    rng = np.random.default_rng(1)
    iq = (0.3 * (rng.standard_normal(5000) + 1j * rng.standard_normal(5000))).astype(np.complex64)
    iq = np.clip(iq.real, -1, 1) + 1j * np.clip(iq.imag, -1, 1)
    path = tmp_path / "noise.cu8"
    write_cu8(path, iq)
    return path, iq


def test_replay_cu8_round_trip_within_quantisation(cu8_file):
    path, iq = cu8_file
    src = FileReplaySource(path, sample_rate_hz=2.4e6, centre_freq_hz=433.92e6)
    out = src.read(len(iq))
    assert out.dtype == np.complex64
    assert np.max(np.abs(out - iq)) < 1 / 127.5      # one 8-bit step
    assert src.centre_freq_hz == 433.92e6 and not src.realtime


def test_replay_loops_and_reads_across_the_end(cu8_file):
    path, _ = cu8_file
    src = FileReplaySource(path, sample_rate_hz=2.4e6)
    first = src.read(3000)
    wrapped = src.read(4000)                        # 2000 to the end, then 2000 from the start
    np.testing.assert_array_equal(wrapped[2000:], first[:2000])


def test_replay_without_loop_raises_at_end(cu8_file):
    path, _ = cu8_file
    src = FileReplaySource(path, sample_rate_hz=2.4e6, loop=False)
    src.read(5000)
    with pytest.raises(SourceError):
        src.read(1)


def test_replay_cfile_is_exact(tmp_path):
    iq = (np.arange(100) * (1 + 2j)).astype(np.complex64)
    path = tmp_path / "ramp.cfile"
    iq.tofile(path)
    np.testing.assert_array_equal(FileReplaySource(path, 1e6).read(100), iq)


def test_replay_missing_or_unknown_file_is_reported(tmp_path):
    with pytest.raises(SourceUnavailable, match="not found"):
        FileReplaySource(tmp_path / "nope.cu8", 2.4e6)
    (tmp_path / "x.wav").write_bytes(b"\0" * 16)
    with pytest.raises(SourceUnavailable, match="unknown IQ format"):
        FileReplaySource(tmp_path / "x.wav", 2.4e6)


def test_replayed_cu8_hops_are_detected_at_true_frequencies(tmp_path):
    """Quantising to 8 bits (like a real dongle) must not break detection.
    Truth is used only here, in the test, to score the detector."""
    fs = 2.4e6
    channels = (-600e3, -200e3, 300e3, 700e3)
    iq, hops = hopping_signal(fs, 0.06, hop_interval_s=5e-3, channels_hz=channels, snr_db=20,
                              symbol_rate=50e3, deviation_hz=12.5e3, seed=3)
    iq = iq / (4 * np.std(iq))                      # keep inside the 8-bit range, like AGC would
    path = tmp_path / "hops.cu8"
    write_cu8(path, iq)
    replay = FileReplaySource(path, fs).read(len(iq))

    float_bursts = detect_bursts(iq, fs)
    bursts = detect_bursts(replay, fs)
    bin_hz = fs / 1024
    # 8-bit replay finds the same bursts as the float IQ...
    assert len(bursts) == len(float_bursts) >= 6
    for b, f in zip(bursts, float_bursts):
        assert abs(b.freq_hz - f.freq_hz) <= bin_hz and abs(b.start_s - f.start_s) < 1e-3
    # ...each one sits on a true hop (tolerance: 2 FFT bins, 1 ms).
    for b in bursts:
        assert any(abs(b.freq_hz - h.freq_hz) < 2 * bin_hz and abs(b.start_s - h.start_s) < 1e-3
                   for h in hops)
    # Every true hop frequency is covered in time by some detection. (Back-to-back hops on
    # the same channel are merged into one burst by segment_bursts -- a P3 property.)
    for h in hops:
        assert any(abs(b.freq_hz - h.freq_hz) < 2 * bin_hz and
                   b.start_s - 1e-3 <= h.start_s <= b.end_s for b in bursts)


# ------------------------------------------------------------------ simulator adapter


def test_simulator_source_returns_iq_only():
    src = SimulatorSource(sample_rate_hz=20e6, seed=0)
    a = src.read(20_000)
    b = src.read(20_000)
    assert isinstance(a, np.ndarray) and a.dtype == np.complex64 and len(a) == 20_000
    assert not np.array_equal(a, b)                 # each read is a new stretch
    assert src.centre_freq_hz == 0.0 and src.limits is None
    with pytest.raises(SourceError):
        src.tune(433e6)


# ------------------------------------------------------------------ RTL-SDR with a fake driver


class FakeRtlSdr:
    """Minimal stand-in for pyrtlsdr.RtlSdr: records settings, returns fixed bytes."""
    valid_gains_db = [0.0, 9.0, 19.7, 29.7, 40.2, 49.6]
    instances: list = []

    def __init__(self, device_index=0):
        self.sample_rate = 0.0
        self.center_freq = 0.0
        self.gain = None
        self.closed = False
        self.fail_reads = False
        FakeRtlSdr.instances.append(self)

    def read_bytes(self, n):
        if self.fail_reads:
            raise OSError("LIBUSB_ERROR_NO_DEVICE")
        return bytes([200, 55] * (n // 2))          # constant +0.57 - 0.57j

    def close(self):
        self.closed = True


@pytest.fixture
def fake_driver(monkeypatch):
    FakeRtlSdr.instances.clear()
    monkeypatch.setattr(rtlsdr_source, "_load_driver", lambda: (FakeRtlSdr, lambda: 1))
    return FakeRtlSdr


def test_rtlsdr_configures_device_and_reads_complex64(fake_driver):
    src = RtlSdrSource(centre_freq_hz=868e6, gain_db=30)
    dev = fake_driver.instances[0]
    assert dev.center_freq == 868e6 and dev.sample_rate == 2.4e6
    assert src.gain_db == 29.7 and dev.gain == 29.7   # snapped to the nearest valid gain
    iq = src.read(1000)
    assert iq.dtype == np.complex64 and len(iq) == 1000
    assert iq[0] == pytest.approx((200 - 127.5) / 127.5 + 1j * (55 - 127.5) / 127.5, abs=1e-6)
    assert src.realtime and src.kind == "rtlsdr"


def test_rtlsdr_tune_and_auto_gain(fake_driver):
    src = RtlSdrSource()
    src.tune(915e6)
    assert src.centre_freq_hz == 915e6
    src.set_gain(None)
    assert src.gain_db is None and fake_driver.instances[0].gain == "auto"


def test_rtlsdr_rejects_out_of_range_frequency_and_rate(fake_driver):
    with pytest.raises(SourceError, match="outside"):
        RtlSdrSource(centre_freq_hz=2.4e9)          # 2.4 GHz drone links are out of reach
    src = RtlSdrSource()
    with pytest.raises(SourceError, match="outside"):
        src.tune(5.8e9)
    with pytest.raises(SourceError, match="sample rate"):
        RtlSdrSource(sample_rate_hz=500e3)          # in librtlsdr's unsupported gap


def test_rtlsdr_missing_device_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(rtlsdr_source, "_load_driver", lambda: (FakeRtlSdr, lambda: 0))
    with pytest.raises(SourceUnavailable, match="No RTL-SDR found.*Zadig"):
        RtlSdrSource()


def test_rtlsdr_open_failure_mentions_driver(monkeypatch):
    class Busy(FakeRtlSdr):
        def __init__(self, device_index=0):
            raise OSError("LIBUSB_ERROR_ACCESS")
    monkeypatch.setattr(rtlsdr_source, "_load_driver", lambda: (Busy, lambda: 1))
    with pytest.raises(SourceUnavailable, match="could not be opened.*WinUSB"):
        RtlSdrSource()


def test_rtlsdr_missing_library_is_a_clear_error(monkeypatch):
    def boom():
        raise SourceUnavailable("RTL-SDR library not available (no DLL)")
    monkeypatch.setattr(rtlsdr_source, "_load_driver", boom)
    with pytest.raises(SourceUnavailable, match="library not available"):
        RtlSdrSource()


def test_rtlsdr_unplugged_mid_stream_raises_source_error(fake_driver):
    src = RtlSdrSource()
    fake_driver.instances[0].fail_reads = True
    with pytest.raises(SourceError, match="unplugged"):
        src.read(100)
    src.close()
    assert fake_driver.instances[0].closed


def test_presets_cite_a_source_and_fit_the_tuning_range():
    for p in rtlsdr_source.PRESETS:
        assert p["source"]
        rtlsdr_source.check_freq(p["centre_freq_hz"])
