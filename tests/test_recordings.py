"""P5.5: public recordings -- fetch + verify, SigMF metadata, streaming int16
replay, detector parameters in Hz/s, and the recording preset in the API.

No real recording is used: tests write small synthetic stand-ins (simulated
hops quantised to int16) so nothing large is downloaded or committed.
"""

import hashlib
import json
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from magnull.api.app import create_app
from magnull.api.live import LiveConfig
from magnull.api.schemas import Site
from magnull.dsp.blocks import BlockDetector
from magnull.dsp.detect import NARROWBAND, WIDEBAND_2G4, params_for_rate
from magnull.sources.recordings import (RECORDINGS, TAMPERE_MAMBO_CONTROL, read_sigmf_meta,
                                        write_sigmf_meta)
from magnull.sources.replay import FileReplaySource, ci16_to_complex64, write_ci16
from magnull.sources.simulator import hopping_signal
from scripts.fetch_recording import FetchError, fetch

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


# ---------------------------------------------------------------- registry / SigMF

def test_tampere_record_matches_the_dataset_and_carries_cc_by_attribution():
    r = TAMPERE_MAMBO_CONTROL
    assert (r.size_bytes, r.md5) == (480_000_000, "235009c8257190ab341715fa5bc28c8c")
    assert (r.sample_rate_hz, r.centre_freq_hz, r.datatype) == (120e6, 2.44e9, "ci16_le")
    assert r.size_bytes == 4 * r.sample_rate_hz * r.duration_s       # 4 bytes per int16 I/Q pair
    for part in ("Vuorenmaa", "Riihonen", "Radio-Frequency Control and Video Signal "
                 "Recordings of Drones", "10.5281/zenodo.4264467", "CC BY 4.0"):
        assert part in r.citation
    # Described only as the dataset does: no protocol name.
    assert "control" in r.description.lower() and "anechoic" in r.description.lower()


def test_sigmf_meta_round_trip(tmp_path):
    path = write_sigmf_meta(TAMPERE_MAMBO_CONTROL, tmp_path)
    raw = json.loads(path.read_text())
    assert raw["global"]["core:datatype"] == "ci16_le"
    assert raw["global"]["core:license"].startswith("https://creativecommons.org/licenses/by/4.0")
    assert raw["global"]["magnull:source_url"].startswith("https://zenodo.org/")
    meta = read_sigmf_meta(path)
    assert meta["sample_rate_hz"] == 120e6 and meta["centre_freq_hz"] == 2.44e9
    assert "zenodo.4264467" in meta["citation"]


# ---------------------------------------------------------------- fetch

def tiny_record(tmp_path, payload: bytes):
    src = tmp_path / "upstream.bin"
    src.write_bytes(payload)
    rec = replace(TAMPERE_MAMBO_CONTROL, id="tiny", name="tiny", size_bytes=len(payload),
                  md5=hashlib.md5(payload).hexdigest())
    return rec, src.as_uri()


def test_fetch_verifies_and_writes_sidecar(tmp_path):
    rec, url = tiny_record(tmp_path, np.arange(4000, dtype="<i2").tobytes())
    data_dir = tmp_path / "data"
    path = fetch(rec, data_dir, url=url, quiet=True)
    assert path.read_bytes() == np.arange(4000, dtype="<i2").tobytes()
    meta = json.loads(rec.meta_path(data_dir).read_text())["global"]
    assert meta["magnull:md5"] == rec.md5 and "CC BY 4.0" in meta["magnull:citation"]
    assert fetch(rec, data_dir, url="file:///nonexistent", quiet=True) == path   # already verified


def test_fetch_rejects_a_bad_checksum_and_leaves_nothing(tmp_path):
    rec, url = tiny_record(tmp_path, b"\x01\x02" * 1000)
    bad = replace(rec, md5="0" * 32)
    data_dir = tmp_path / "data"
    with pytest.raises(FetchError, match="MD5"):
        fetch(bad, data_dir, url=url, quiet=True)
    assert list((data_dir / "recordings").iterdir()) == []      # no data file, no .part


# ---------------------------------------------------------------- streaming int16 replay

def test_ci16_conversion_scale_and_order():
    raw = np.array([16384, -16384, 0, 32767], dtype="<i2")
    out = ci16_to_complex64(raw)
    assert out.dtype == np.complex64
    np.testing.assert_allclose(out, [0.5 - 0.5j, 0 + 32767 / 32768 * 1j])


def test_ci16_replay_streams_blocks_without_loading_the_file(tmp_path):
    rng = np.random.default_rng(0)
    iq = (0.1 * (rng.standard_normal(1_000_000) + 1j * rng.standard_normal(1_000_000))
          ).astype(np.complex64)
    write_ci16(tmp_path / "x.ci16", iq)                      # 4 MB on disk
    src = FileReplaySource(tmp_path / "x.ci16", 120e6)
    tracemalloc.start()
    blocks = [src.read(10_000) for _ in range(100)]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # 100 blocks kept = 8 MB of complex64; a whole-file load would add >= 8 MB more.
    assert peak < 8e6 + 2e6
    np.testing.assert_allclose(np.concatenate(blocks), iq, atol=1 / 32768)


# ---------------------------------------------------------------- detector in Hz / s

def test_profiles_reproduce_the_old_bin_defaults():
    for params, fs in ((WIDEBAND_2G4, 20e6), (NARROWBAND, 2.4e6)):
        b = params.in_bins(fs)
        assert (b.fft_size, b.guard_bins, b.train_bins, b.train_rows, b.min_cells) == \
               (1024, 24, 16, 2, 6)
        assert (b.wide_factor, b.wide_guard_bins, b.wide_train_bins) == (16, 20, 6)
    assert params_for_rate(120e6) is WIDEBAND_2G4 and params_for_rate(2.4e6) is NARROWBAND


def test_widths_stay_physical_at_120_msps():
    b = WIDEBAND_2G4.in_bins(120e6)
    bin_hz, row_s = 120e6 / b.fft_size, b.fft_size / 120e6
    assert b.fft_size == 8192                                   # closest to a 19.5 kHz bin
    assert abs(b.guard_bins * bin_hz - WIDEBAND_2G4.guard_hz) <= bin_hz / 2
    assert abs(b.train_bins * bin_hz - WIDEBAND_2G4.train_hz) <= bin_hz / 2
    assert abs(b.train_rows * row_s - WIDEBAND_2G4.train_time_s) <= row_s / 2 + 1e-12
    assert b.min_cells == 6                                     # one cell = 1 Hz*s at any rate


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    """40 ms of illustrative GFSK hops at 120 MS/s, quantised to int16 as a SigMF pair."""
    d = tmp_path_factory.mktemp("rec")
    channels = tuple(np.linspace(-40e6, 40e6, 9))
    iq, hops = hopping_signal(120e6, 0.04, hop_interval_s=5e-3, channels_hz=channels,
                              snr_db=20, seed=3)
    rec = replace(TAMPERE_MAMBO_CONTROL, id="standin", name="standin")
    rec.data_path(d).parent.mkdir(parents=True)
    write_ci16(rec.data_path(d), iq * (0.05 / np.std(iq)))
    write_sigmf_meta(rec, d)
    return rec, d, hops


def test_detector_finds_hops_at_120_msps_from_a_ci16_sigmf_file(stand_in):
    rec, d, hops = stand_in
    src = FileReplaySource.from_sigmf(rec.meta_path(d), loop=False)
    assert src.sample_rate_hz == 120e6 and src.fmt == "ci16"
    det = BlockDetector(src.sample_rate_hz)
    bursts, t, n = [], 0.0, 1_200_000
    while (src.n_samples - int(t * 120e6)) >= n:
        bursts += det.process(src.read(n), t).bursts
        t += n / 120e6
    bursts += det.flush()
    found = [any(b.start_s < h.end_s and b.end_s > h.start_s
                 and abs(b.freq_hz - h.freq_hz) < h.bandwidth_hz / 2 for b in bursts)
             for h in hops]
    assert np.mean(found) >= 0.95
    # Bandwidth within 10 %: 99 % edges are found to +/- 1 bin each (2 x 14.6 kHz
    # = 5.6 % of the ~520 kHz truth at 8192 points), plus quantisation and noise.
    hit = [b for b in bursts if b.duration_s > 3e-3]
    assert np.median([b.bandwidth_hz for b in hit]) == pytest.approx(hops[0].bandwidth_hz, rel=0.10)
    # Durations are hops of 4 ms, stitched across 10 ms block edges.
    assert np.median([b.duration_s for b in hit]) == pytest.approx(4e-3, abs=2 * 8192 / 120e6)


# ---------------------------------------------------------------- API preset

def test_recording_preset_needs_a_download_first(tmp_path):
    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=tmp_path))) as c:
        listed = c.get("/recordings").json()
        assert [r["id"] for r in listed] == list(RECORDINGS)
        assert listed[0]["available"] is False and "zenodo.4264467" in listed[0]["citation"]
        r = c.post("/source", json=dict(kind="replay", recording="tampere_mambo_control_2g"))
    assert r.status_code == 503 and "scripts.fetch_recording" in r.json()["detail"]


def test_recording_preset_replays_with_citation(stand_in, tmp_path):
    rec, d, _ = stand_in
    data_dir = tmp_path / "data"
    real = TAMPERE_MAMBO_CONTROL
    real.data_path(data_dir).parent.mkdir(parents=True)
    real.data_path(data_dir).write_bytes(rec.data_path(d).read_bytes())   # stand-in bytes
    write_sigmf_meta(real, data_dir)
    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=data_dir))) as c:
        st = c.post("/source", json=dict(kind="replay", recording=real.id)).json()
        cfg = c.get("/config").json()
    assert st["kind"] == "replay" and st["recording"]["id"] == real.id
    assert "CC BY 4.0" in st["recording"]["citation"]
    assert st["sample_rate_hz"] == 120e6 and st["centre_freq_hz"] == 2.44e9
    assert cfg["fft_size"] == 8192
