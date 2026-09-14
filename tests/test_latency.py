import numpy as np
import pytest

from event_latency.labels.latency import (
    sqrt_band,
    calibrate_k, crossing_level, first_crossing, label_path, normalised_path,
)

SIGMA = 0.02


def test_a_flat_path_never_crosses():
    z = normalised_path(np.zeros(21), sqrt_band(SIGMA, 21))
    assert first_crossing(z, k=2.0) is None
    assert label_path(z, k=2.0, h=20) == (20, False)      # censored, not 20 observed


def test_a_big_day_zero_move_crosses_immediately():
    ar = np.zeros(21); ar[0] = 3 * SIGMA
    assert label_path(normalised_path(ar, sqrt_band(SIGMA, len(ar))), k=2.0, h=20) == (0, True)


def test_the_band_widens_so_a_slow_drift_must_outpace_sqrt_n():
    """A constant drift of 0.5 sd/day reaches k=2 only once n*0.5 >= 2*sqrt(n),
    i.e. n >= 16 -- the band grows too, it is not a fixed threshold."""
    z = normalised_path(np.full(40, 0.5 * SIGMA), sqrt_band(SIGMA, 40))
    assert first_crossing(z, k=2.0) == 15                  # 0-indexed session 16


def test_censoring_is_a_horizon_property_not_a_path_property():
    """The same path is observed at one horizon and censored at a shorter one."""
    z = normalised_path(np.full(40, 0.5 * SIGMA), sqrt_band(SIGMA, 40))
    assert label_path(z, k=2.0, h=20) == (15, True)
    assert label_path(z, k=2.0, h=10) == (10, False)


def test_crossing_level_is_the_smallest_k_that_crosses():
    ar = np.zeros(21); ar[0] = 2.5 * SIGMA
    z = normalised_path(ar, sqrt_band(SIGMA, len(ar)))
    level = crossing_level(z, h=20)

    assert level == pytest.approx(2.5)
    assert first_crossing(z, k=level - 1e-9) is not None
    assert first_crossing(z, k=level + 1e-9) is None


def test_calibration_hits_its_target_exit_rate():
    levels = np.arange(1, 1001) / 100        # uniform on (0.01, 10]
    k = calibrate_k(levels, target_exit_rate=0.05)
    assert (levels >= k).mean() == pytest.approx(0.05, abs=0.01)


def test_sign_does_not_matter_only_magnitude():
    up = np.zeros(21); up[0] = 3 * SIGMA
    assert np.allclose(normalised_path(up, sqrt_band(SIGMA, len(up))), normalised_path(-up, sqrt_band(SIGMA, len(up))))


def test_zero_sigma_is_rejected_rather_than_dividing_by_zero():
    with pytest.raises(ValueError, match="sigma1 must be positive"):
        sqrt_band(0.0, 5)


def test_band_length_must_match_the_path():
    with pytest.raises(ValueError, match="band has 5 entries for 10 returns"):
        normalised_path(np.zeros(10), sqrt_band(SIGMA, 5))
