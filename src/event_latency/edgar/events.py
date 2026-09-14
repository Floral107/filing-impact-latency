"""Assemble the 8-K event table.

Discovery reads the submissions API per listed CIK rather than the quarterly
master index. That looks like a step backwards -- master.idx is the
survivorship-free source -- but it is not, because delisted companies cannot be
priced on any source available to us. The universe collapses to survivors at
the price join whatever we do here, so paying 10x the requests to enumerate
companies we can never use would buy nothing. index.py stays as the thing that
*measured* that loss (85.9% of 2005 8-K filers are gone); this module builds
the sample we can actually work with.

Event day 0 is the first trading session in which the market could react. From
step 2, 89.4% of Item 2.02 filings land outside the session, so this is not a
formality: an after-close filing reacts on the NEXT session, and treating it as
same-day would shift every such label by a full day in the direction that makes
the market look faster than it is.
"""

from __future__ import annotations

from datetime import time

import pandas as pd

from event_latency.edgar.client import EdgarClient
from event_latency.edgar.filings import filing_index, item_codes

_TICKER_MAP = "https://www.sec.gov/files/company_tickers.json"
_MARKET_CLOSE = time(16, 0)


def listed_ciks(client: EdgarClient) -> pd.DataFrame:
    """CIK -> ticker for companies listed TODAY. One CIK may hold several
    tickers (dual share classes), so this is a frame, not a dict."""
    rows = client.get_json(_TICKER_MAP).values()
    return pd.DataFrame(rows).rename(columns={"cik_str": "cik", "title": "company"})


def events_for_cik(
    client: EdgarClient, cik: int, item: str | None = "2.02", start: str = "2015-01-01"
) -> pd.DataFrame:
    """Every 8-K filed by `cik` since `start`, optionally only those carrying `item`.

    `item=None` means no item filter. It is not the empty string: `item_codes("")`
    is `[]`, so an empty string would filter everything out while looking like
    "no filter".
    """
    df = filing_index(client, cik)
    df = df[df.form.eq("8-K") & ~df.accepted_is_placeholder]
    df = df[df.accepted >= pd.Timestamp(start, tz=df.accepted.dt.tz)]
    if item is not None:
        # .astype(bool) is load-bearing: `.apply` over an EMPTY Series returns
        # object dtype, and pandas reads a non-bool Series in df[...] as column
        # selection rather than a row mask -- silently returning a frame with no
        # columns at all. 29% of filers have no 8-K in a given window.
        keep = df["items"].fillna("").apply(lambda s: item in item_codes(s)).astype(bool)
        df = df[keep]
    return df.rename(columns={"accepted": "t0"}).reset_index(drop=True)


def first_reactable_session(sessions: pd.DatetimeIndex, t0: pd.Timestamp):
    """The first trading session in which the market can respond to `t0`.

    Filed before the close, the market can react the same day. Filed at or
    after the close, it cannot -- the next session is the earliest. Weekends
    and holidays fall out for free because `sessions` is the actual trading
    calendar of the security, taken from its own price history.
    """
    day = t0.tz_localize(None).normalize()
    after = sessions > day if t0.time() >= _MARKET_CLOSE else sessions >= day
    candidates = sessions[after]
    return candidates[0] if len(candidates) else None


def first_reactable_bar(bars: pd.DatetimeIndex, t0: pd.Timestamp):
    """The first intraday bar that can carry a reaction to `t0`.

    The bar whose *start* is at or after t0. A bar already underway when t0
    landed contains pre-event prices, so using it would leak the counterfactual
    into the label. For an in-session filing this discards up to one bar of
    genuine reaction -- the conservative direction, since the alternative
    manufactures apparent impact before the event.

    Pre-market and after-close filings fall through to the next session's first
    bar, which carries the overnight move. That is correct: it is the first
    moment the market could trade on the news.
    """
    later = bars[bars >= t0]
    return later[0] if len(later) else None
