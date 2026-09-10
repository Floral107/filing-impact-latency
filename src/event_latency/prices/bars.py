"""Daily adjusted bars, cached to Parquet.

Source is yfinance rather than Alpaca for v0, for two reasons found in Phase 1:

  * Alpaca has no data before 2016 on ANY plan ("Since 2016" for both Basic and
    Algo Trader Plus), which would cap the study period regardless of tier.
  * The free tier's historical bars come from the `iex` feed -- the only one
    "usable without subscription" -- covering ~2.5% of US volume. A daily close
    built from IEX trades is not the official closing-auction price from the
    listing exchange, and the gap is worst in exactly the mid-cap band this
    project targets.

Alpaca remains the intended v1 intraday source, where its limitations are
already recorded as an open question rather than a silent cost.

Bars are auto-adjusted for splits AND dividends. Unadjusted data would put a
4:1 split through the return series as a -75% single day -- an "abnormal
return" so large it breaks through any noise band, so every split would be
labelled a maximal-impact event.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

_COLUMNS = ["open", "high", "low", "close", "volume"]


def daily_bars(ticker: str, cache_dir: Path | str, refresh: bool = False) -> pd.DataFrame:
    """Full available daily history for `ticker`, split- and dividend-adjusted.

    The whole history is cached in one file per ticker -- a few hundred KB --
    so callers slice by date rather than parameterising the fetch.

    Raises on an empty result instead of caching it. An empty frame from a
    transient block is indistinguishable from a genuinely dead ticker, and
    caching one would mean never retrying.
    """
    path = Path(cache_dir) / f"{ticker.upper()}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    raw = yf.Ticker(ticker).history(period="max", auto_adjust=True)
    if raw.empty:
        raise ValueError(f"no price history returned for {ticker!r}")

    df = raw.rename(columns=str.lower)[_COLUMNS]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def has_estimation_window(
    bars: pd.DataFrame, t0, min_trading_days: int = 250
) -> bool:
    """Does `bars` hold enough history before `t0` to fit the market model?

    This doubles as the guard against ticker reuse, which is the reason it is
    a hard check rather than a nicety. A delisted ticker can be reassigned to
    a different company: "BBBY" today is not Bed Bath & Beyond, and returns 38
    bars starting in 2026 without any error. Joining a 2019 event to it would
    silently price the wrong company. Demanding a full estimation window
    before t0 rejects that case automatically.
    """
    cutoff = pd.Timestamp(t0).tz_localize(None).normalize()
    return int((bars.index < cutoff).sum()) >= min_trading_days
