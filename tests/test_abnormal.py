import numpy as np
import pandas as pd
import pytest

from event_latency.labels.abnormal import (
    MarketModel, abnormal_returns, car, estimation_window, fit_market_model, returns,
)

ALPHA, BETA = 0.0002, 1.3


def _series(values, start="2015-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_recovers_parameters_we_chose_ourselves():
    """The only test that proves the regression is right rather than plausible."""
    rng = np.random.default_rng(7)
    market = rng.normal(0, 0.01, 1000)
    stock = ALPHA + BETA * market + rng.normal(0, 0.015, 1000)

    m = fit_market_model(_series(stock), _series(market))
    assert m.beta == pytest.approx(BETA, abs=0.15)
    assert m.alpha == pytest.approx(ALPHA, abs=0.0015)
    assert m.resid_sd == pytest.approx(0.015, abs=0.002)
    assert m.n_obs == 1000


def test_a_stock_that_is_exactly_the_model_has_no_abnormal_return():
    market = _series(np.linspace(-0.02, 0.02, 200))
    stock = ALPHA + BETA * market
    m = fit_market_model(stock, market)

    assert m.r_squared == pytest.approx(1.0)
    assert abnormal_returns(stock, market, m).abs().max() < 1e-12


def test_dates_are_aligned_not_positionally_zipped():
    """A misalignment would pair each return with the wrong day's market move."""
    rng = np.random.default_rng(3)
    market = _series(rng.normal(0, 0.01, 300))
    stock = (ALPHA + BETA * market).iloc[50:]  # starts 50 sessions later

    m = fit_market_model(stock, market)
    assert m.n_obs == 250
    assert m.beta == pytest.approx(BETA, abs=1e-6)


def test_too_few_overlapping_observations_raises():
    s = _series(np.zeros(20))
    with pytest.raises(ValueError, match="overlapping observations"):
        fit_market_model(s, s)


def test_estimation_window_stops_short_of_the_event():
    sessions = pd.bdate_range("2015-01-01", periods=400)
    day0 = sessions[300]
    win = estimation_window(sessions, day0)

    assert len(win) == 220                      # 250 - 30
    assert win[-1] == sessions[269]             # 31 sessions before day0
    assert day0 not in win


def test_estimation_window_clamps_when_history_is_short():
    sessions = pd.bdate_range("2015-01-01", periods=100)
    win = estimation_window(sessions, sessions[60])
    assert win[0] == sessions[0] and len(win) == 30


def test_car_accumulates_from_the_first_day():
    ar = _series([0.01, -0.02, 0.03])
    assert list(car(ar).round(10)) == [0.01, -0.01, 0.02]


def test_returns_are_computed_from_adjusted_closes():
    bars = pd.DataFrame({"close": [100.0, 110.0, 99.0]},
                        index=pd.bdate_range("2015-01-01", periods=3))
    assert list(returns(bars).round(4)) == [0.1, -0.1]
