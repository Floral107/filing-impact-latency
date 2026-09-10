import pandas as pd
import pytest

from event_latency.prices.bars import daily_bars, has_estimation_window


def _bars(start: str, n: int) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=n, name="date")
    return pd.DataFrame({"close": range(n)}, index=idx)


def test_reused_ticker_is_rejected_for_an_older_event():
    """'BBBY' today is a different company: 38 bars starting 2026. A 2019
    event joined to it would silently price the wrong security."""
    reused = _bars("2026-07-17", 38)
    assert not has_estimation_window(reused, "2019-06-01")


def test_a_long_history_passes_for_an_event_inside_it():
    assert has_estimation_window(_bars("2015-01-01", 2000), "2023-06-01")


def test_history_that_starts_just_before_the_event_is_still_rejected():
    assert not has_estimation_window(_bars("2023-01-02", 400), "2023-06-01")


def test_a_tz_aware_t0_is_handled():
    t0 = pd.Timestamp("2023-06-01 16:22", tz="America/New_York")
    assert has_estimation_window(_bars("2015-01-01", 2000), t0)


def test_empty_history_raises_and_is_not_cached(tmp_path, monkeypatch):
    """Caching an empty frame would make a transient block permanent."""
    class FakeTicker:
        def __init__(self, symbol): pass
        def history(self, **kwargs): return pd.DataFrame()

    monkeypatch.setattr("event_latency.prices.bars.yf.Ticker", FakeTicker)
    with pytest.raises(ValueError, match="no price history"):
        daily_bars("DEAD", tmp_path)
    assert not (tmp_path / "DEAD.parquet").exists()
