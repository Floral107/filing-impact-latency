import numpy as np
import pandas as pd
import pytest

from event_latency.prices.intraday import _merge, hourly_bars, slot_of_day


def _bars(start, n, price=100.0):
    idx = pd.date_range(start, periods=n, freq="h", tz="America/New_York", name="ts")
    return pd.DataFrame(
        {"open": price, "high": price, "low": price, "close": float(price),
         "volume": 1000.0}, index=idx)


def test_merge_keeps_history_the_new_fetch_no_longer_covers():
    old, new = _bars("2024-01-01 09:30", 100), _bars("2024-01-03 13:30", 100)
    merged = _merge(old, new)
    assert merged.index.min() == old.index.min()
    assert merged.index.max() == new.index.max()
    assert merged.index.is_monotonic_increasing and not merged.index.has_duplicates


def test_merge_rescales_old_bars_when_a_split_changed_the_adjustment():
    """Cached bars were adjusted pre-split; the new fetch re-adjusts everything.
    Concatenating naively would put a fake 4x jump at the seam."""
    old = _bars("2024-01-01 09:30", 100, price=400.0)
    new = _bars("2024-01-03 13:30", 100, price=100.0)      # 4:1 split re-adjustment

    merged = _merge(old, new)
    assert merged["close"].nunique() == 1                   # seam is continuous
    assert merged["close"].iloc[0] == pytest.approx(100.0)
    assert merged["volume"].iloc[0] == pytest.approx(4000.0)  # volume scales inversely


def test_merge_leaves_prices_alone_when_nothing_split():
    old, new = _bars("2024-01-01 09:30", 100), _bars("2024-01-03 13:30", 100)
    assert _merge(old, new)["close"].iloc[0] == pytest.approx(100.0)


def test_no_overlap_raises_because_the_gap_can_never_be_refetched():
    old, new = _bars("2020-01-01 09:30", 10), _bars("2024-01-01 09:30", 10)
    with pytest.raises(ValueError, match="do not overlap"):
        _merge(old, new)


def test_slot_of_day_numbers_bars_within_each_session():
    idx = pd.DatetimeIndex(
        ["2024-03-04 09:30", "2024-03-04 10:30", "2024-03-04 11:30",
         "2024-03-05 09:30", "2024-03-05 10:30"], tz="America/New_York")
    assert list(slot_of_day(idx)) == [0, 1, 2, 0, 1]


def test_empty_fetch_falls_back_to_cache_rather_than_destroying_it(tmp_path, monkeypatch):
    path = tmp_path / "AAA.parquet"
    _bars("2024-01-01 09:30", 10).to_parquet(path)

    class FakeTicker:
        def __init__(self, symbol): pass
        def history(self, **kw): return pd.DataFrame()

    monkeypatch.setattr("event_latency.prices.intraday.yf.Ticker", FakeTicker)
    assert len(hourly_bars("AAA", tmp_path)) == 10


def test_empty_fetch_with_no_cache_raises(tmp_path, monkeypatch):
    class FakeTicker:
        def __init__(self, symbol): pass
        def history(self, **kw): return pd.DataFrame()

    monkeypatch.setattr("event_latency.prices.intraday.yf.Ticker", FakeTicker)
    with pytest.raises(ValueError, match="no hourly history"):
        hourly_bars("AAA", tmp_path)
