"""Hourly bars, cached to Parquet, with a sliding-window cache that accumulates.

Yahoo serves at most **730 days** of hourly data and refuses older ranges
outright ("The requested range must be within the last 730 days"). The window
slides forward, so history we do not capture is lost permanently. The cache is
therefore not a speed optimisation -- it is the archive, and every fetch is
merged into it rather than replacing it.

Merging across a split is the trap. Cached bars were adjusted as of their fetch
date; a later fetch re-adjusts the whole series, so naively concatenating puts a
fake jump at the seam. Rather than track corporate actions, `_merge` measures the
adjustment change on the overlap the two fetches share and rescales the older
part by it. Self-correcting, and it needs no split calendar.

Sessions hold 7 bars (09:30, 10:30, ... 15:30 ET), the last covering only 30
minutes. Bar-to-bar returns across the 16:00 -> 09:30 boundary are *overnight*
returns: one bar of elapsed trading time carrying ~17.5 hours of calendar risk.
Variance is therefore strongly non-constant across slots, and any noise band
built on these bars has to use a per-slot variance profile rather than sigma*sqrt(n).
`slot_of_day` exposes the position needed for that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ET = "America/New_York"
SESSION_BARS = 7
_OHLC = ["open", "high", "low", "close"]
_COLUMNS = _OHLC + ["volume"]


def _merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Splice `new` onto `old`, rescaling `old` if the adjustment basis moved."""
    overlap = old.index.intersection(new.index)
    if not len(overlap):
        raise ValueError(
            "cached bars and the new fetch do not overlap: history older than "
            "730 days has been lost and cannot be re-fetched"
        )
    ratio = float((new.loc[overlap, "close"] / old.loc[overlap, "close"]).median())
    if not np.isclose(ratio, 1.0, rtol=0.01):        # a split re-adjusted the series
        old = old.copy()
        old[_OHLC] *= ratio
        old["volume"] /= ratio                        # volume scales inversely to price
    return pd.concat([old[~old.index.isin(new.index)], new]).sort_index()


def hourly_bars(ticker: str, cache_dir: Path | str, refresh: bool = True) -> pd.DataFrame:
    """Hourly bars in ET, split- and dividend-adjusted, accumulated across fetches."""
    path = Path(cache_dir) / f"{ticker.upper()}.parquet"
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and not refresh:
        return cached

    raw = yf.Ticker(ticker).history(period="730d", interval="60m", auto_adjust=True)
    if raw.empty:
        if cached is not None:
            return cached
        raise ValueError(f"no hourly history returned for {ticker!r}")

    fresh = raw.rename(columns=str.lower)[_COLUMNS]
    fresh.index = pd.to_datetime(fresh.index).tz_convert(ET)
    fresh.index.name = "ts"

    merged = fresh if cached is None else _merge(cached, fresh)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path)
    return merged


def slot_of_day(index: pd.DatetimeIndex) -> pd.Series:
    """0-based position of each bar within its own session.

    Slot 0 carries the overnight gap and is far more volatile than the rest;
    the final slot spans only 30 minutes. Both matter for the variance profile.
    """
    return index.to_series().groupby(index.normalize()).cumcount()
