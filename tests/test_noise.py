import numpy as np
import pandas as pd
import pytest

from event_latency.labels.noise import car_sd, daily_sd, noise_band


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=len(values)))


def _ar1(rho, n, sd=0.02, seed=0):
    """AR(1) noise: rho<0 is the bid-ask-bounce pattern seen in real data."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sd, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return _series(out)


def test_band_is_exactly_daily_sd_times_sqrt_tau():
    ar = _ar1(0.0, 500)
    band = noise_band(ar, [1, 4, 20])
    assert band[1] == pytest.approx(daily_sd(ar))
    assert band[4] == pytest.approx(daily_sd(ar) * 2)
    assert band[20] == pytest.approx(daily_sd(ar) * np.sqrt(20))


def test_band_widens_monotonically_with_tau():
    band = noise_band(_ar1(0.0, 500), [1, 2, 5, 10, 20])
    assert list(band.index) == [1, 2, 5, 10, 20]
    assert band.is_monotonic_increasing


def test_band_ignores_autocorrelation_by_design():
    """rho is folded into the calibrated k, not estimated per stock. Two series
    with the same daily sd get the same band whatever their autocorrelation."""
    a, b = _ar1(-0.15, 20000), _ar1(0.15, 20000, seed=1)
    b = b * (daily_sd(a) / daily_sd(b))
    assert noise_band(a, [20])[20] == pytest.approx(noise_band(b, [20])[20], rel=1e-9)


def test_car_sd_still_detects_the_autocorrelation_the_band_ignores():
    """The diagnostic that justified folding rho into k must keep working."""
    neg, pos = _ar1(-0.15, 20000), _ar1(0.15, 20000)
    assert car_sd(neg, 20) / (car_sd(neg, 1) * np.sqrt(20)) < 0.95
    assert car_sd(pos, 20) / (car_sd(pos, 1) * np.sqrt(20)) > 1.05


def test_car_sd_matches_the_band_for_iid_returns():
    ar = _ar1(0.0, 20000)
    assert car_sd(ar, 20) == pytest.approx(noise_band(ar, [20])[20], rel=0.05)


def test_too_few_observations_raise_rather_than_returning_a_fragile_number():
    with pytest.raises(ValueError, match="need >="):
        daily_sd(_series(np.zeros(10)))
    with pytest.raises(ValueError, match="need >="):
        car_sd(_series(np.zeros(40)), 20)


def test_tau_below_one_is_rejected():
    with pytest.raises(ValueError, match="tau must be"):
        car_sd(_series(np.zeros(100)), 0)
