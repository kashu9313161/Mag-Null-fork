"""Free-space link budget: hand-computed values and scaling laws."""

import math

import pytest

from magnull.geo.propagation import (FSPL_CONSTANT_DB, LinkBudget, coverage_estimate,
                                     distance_for_fspl, fspl_db, radio_horizon_m,
                                     sensitivity_dbm, thermal_noise_dbm)


def test_fspl_constant_is_minus_147_55():
    assert FSPL_CONSTANT_DB == pytest.approx(-147.55, abs=0.005)


@pytest.mark.parametrize("d_m, f_hz, expected_db", [
    (1000.0, 1e9, 60 + 180 - 147.55),               # 92.45 dB, by hand
    (1000.0, 2.4e9, 60 + 187.6042 - 147.55),        # ~100.05 dB, the textbook 2.4 GHz/1 km figure
    (6000.0, 868e6, 75.5630 + 178.7698 - 147.55),   # the 6 km reference ring at 868 MHz
    (1.0, 1e6, 0 + 120 - 147.55),
])
def test_fspl_matches_hand_computed_values(d_m, f_hz, expected_db):
    assert fspl_db(d_m, f_hz) == pytest.approx(expected_db, abs=0.01)


def test_fspl_grows_6db_per_doubling_of_distance_or_frequency():
    base = fspl_db(1500, 433e6)
    assert fspl_db(3000, 433e6) - base == pytest.approx(20 * math.log10(2), abs=1e-9)
    assert fspl_db(1500, 866e6) - base == pytest.approx(20 * math.log10(2), abs=1e-9)


def test_fspl_rejects_non_positive_inputs():
    with pytest.raises(ValueError):
        fspl_db(0, 1e9)


def test_distance_for_fspl_inverts_fspl():
    for d in (10.0, 6000.0, 123_456.0):
        assert distance_for_fspl(fspl_db(d, 915e6), 915e6) == pytest.approx(d, rel=1e-9)


def test_thermal_noise_and_sensitivity():
    assert thermal_noise_dbm(1e6) == pytest.approx(-114.0)     # -174 + 60
    assert thermal_noise_dbm(125e3) == pytest.approx(-174 + 50.969, abs=1e-3)
    assert sensitivity_dbm(1e6, noise_figure_db=6, required_snr_db=10) == pytest.approx(-98.0)


def test_radio_horizon_matches_the_4_12_sqrt_h_rule():
    # Common rule of thumb for k = 4/3: d_km ~= 4.12 * (sqrt(h1) + sqrt(h2)), h in metres.
    d = radio_horizon_m(10, 120)
    assert d / 1000 == pytest.approx(4.12 * (math.sqrt(10) + math.sqrt(120)), rel=0.005)


def test_range_doubles_with_6db_more_eirp_and_halves_with_double_frequency():
    tall = dict(rx_height_m=1e6, emitter_height_m=1e6)     # push the horizon out of the way
    base = coverage_estimate(LinkBudget(**tall))["free_space_range_m"]
    louder = coverage_estimate(LinkBudget(emitter_eirp_dbm=14 + 20 * math.log10(2), **tall))
    higher = coverage_estimate(LinkBudget(freq_hz=2 * 868e6, **tall))
    assert louder["free_space_range_m"] == pytest.approx(2 * base, rel=1e-9)
    assert higher["free_space_range_m"] == pytest.approx(base / 2, rel=1e-9)


def test_default_budget_by_hand():
    # Sensitivity = -174 + 10log10(125e3) + 6 + 10 = -107.03 dBm
    # Max loss    = 14 + 2.15 - 2 + 107.03        = 121.18 dB
    # 20log10(d)  = 121.18 + 147.55 - 178.77      = 89.96  -> d ~= 31.5 km
    est = coverage_estimate(LinkBudget())
    assert est["sensitivity_dbm"] == pytest.approx(-107.03, abs=0.01)
    assert est["max_path_loss_db"] == pytest.approx(121.18, abs=0.01)
    assert est["free_space_range_m"] == pytest.approx(31_500, rel=0.01)


def test_range_is_capped_by_radio_horizon():
    est = coverage_estimate(LinkBudget(emitter_eirp_dbm=40, rx_height_m=2, emitter_height_m=2))
    assert est["limited_by"] == "radio horizon"
    assert est["range_m"] == est["radio_horizon_m"] < est["free_space_range_m"]


def test_reference_margin_is_consistent_with_range():
    # Positive margin at 6 km <=> the free-space range is beyond 6 km.
    for eirp in (-30.0, 0.0, 14.0):
        est = coverage_estimate(LinkBudget(emitter_eirp_dbm=eirp), reference_m=6000)
        assert (est["margin_at_reference_db"] > 0) == (est["free_space_range_m"] > 6000)
