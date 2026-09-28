"""Assemble the modelling dataset: (features, duration, observed) per event.

The target population is **in-session events only**. For the ~92% of 8-K filings
arriving outside trading hours, the opening auction is the first moment the market
can react and it takes it -- 75.5% of detected impact lands in the first tradeable
bar. Latency there is not zero, it is unobservable, and including those events
would train a model on a target that does not exist. Phase 2 step 5 has the
measurement.

`k` is not recalibrated here. It comes from config, fixed at the value the
deconvolution run measured for these exact H/EST/GAP settings. Recalibrating per
run would let the label drift between runs and make results incomparable.

Four cleaning rules. From the hand-audit (Phase 5 step 2): a later filing from
the same company censors the event at the bar before its own first bar; an event
is dropped if the price had already moved before t0 -- the session's opening bar
for a filing after it, the overnight gap for a filing inside it; and filers that
are not operating companies are dropped. From reading the detection model's
worst predictions (step 4): an event is dropped if its filing says the press
release went out on an earlier day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd

from event_latency.edgar.events import events_for_cik, first_reactable_bar
from event_latency.edgar.releases import filing_text, released_before
from event_latency.edgar.filings import item_codes
from event_latency.features.build import build as build_features
from event_latency.labels.abnormal import abnormal_returns, fit_market_model
from event_latency.labels.latency import label_path, normalised_path
from event_latency.labels.noise import cumulative_band, variance_profile
from event_latency.prices.intraday import SESSION_BARS, slot_of_day

# 9.01 is an attachment marker carried by nearly every other item; 5.07 is
# shareholder-vote results, frequent but not price-moving.
NON_EVENT_ITEMS = frozenset({"9.01", "5.07"})
SESSION_OPEN, SESSION_CLOSE = time(9, 30), time(16, 0)


def in_session(t0: pd.Timestamp) -> bool:
    return SESSION_OPEN <= t0.time() < SESSION_CLOSE


def primary_item(items: str) -> str:
    """The first material item code on a filing, or "other" if it has none."""
    return next((c for c in item_codes(items) if c not in NON_EVENT_ITEMS), "other")


@dataclass(frozen=True)
class EventModel:
    """What an event's label is built from.

    Exposed separately from `event_path` so diagnostics -- the hand-audit plots,
    the check for movement before t0 -- use exactly the numbers the label used
    rather than a reimplementation of them.
    """

    anchor: int              # position of the first reactable bar in the hourly index
    ar: pd.Series            # abnormal returns over the whole hourly index
    profile: np.ndarray      # per-slot variance of AR in the estimation window
    slots: pd.Series         # slot-of-day of every bar
    window: pd.DatetimeIndex  # the estimation-window bars the model and profile came from


def event_model(
    hourly: pd.DataFrame,
    market_returns: pd.Series,
    t0: pd.Timestamp,
    horizon: int,
    est_sessions: int,
    gap_sessions: int,
) -> EventModel | None:
    """Fit the event's market model and noise profile, or None if unusable."""
    anchor = first_reactable_bar(hourly.index, t0)
    if anchor is None:
        return None

    bars = hourly.index
    sessions = pd.DatetimeIndex(bars.normalize().unique())
    i, s = bars.get_loc(anchor), sessions.get_loc(anchor.normalize())
    if s < est_sessions or i + horizon >= len(bars):
        return None

    window = bars[bars.normalize().isin(sessions[s - est_sessions : s - gap_sessions])]
    stock_returns = hourly.close.pct_change(fill_method=None).dropna()
    model = fit_market_model(stock_returns.reindex(window).dropna(), market_returns)

    ar = abnormal_returns(stock_returns, market_returns, model)
    slots = slot_of_day(bars)
    profile = variance_profile(ar.reindex(window).dropna(), slots, SESSION_BARS)
    return EventModel(anchor=i, ar=ar, profile=profile, slots=slots, window=window)


def event_path(
    hourly: pd.DataFrame,
    market_returns: pd.Series,
    t0: pd.Timestamp,
    horizon: int,
    est_sessions: int,
    gap_sessions: int,
):
    """The event's CAR path measured in band-widths, or None if unusable.

    Returns `z`, where `z[n] = |CAR(0,n)| / sigma(n)` and sigma comes from the
    per-slot variance profile rather than sigma*sqrt(n) -- hourly bars are not
    exchangeable, since slot 0 carries the overnight gap.
    """
    m = event_model(hourly, market_returns, t0, horizon, est_sessions, gap_sessions)
    if m is None:
        return None
    return normalised_path(*event_segment(hourly, m, horizon))


def event_segment(hourly: pd.DataFrame, m: EventModel, horizon: int):
    """(abnormal returns, noise band) for bars 0..horizon from the anchor.

    The one place the label's inputs are cut, so the audit plots and the label
    cannot drift apart.
    """
    segment = hourly.index[m.anchor : m.anchor + horizon + 1]
    band = cumulative_band(m.profile, m.slots.reindex(segment).to_numpy())
    return m.ar.reindex(segment).fillna(0.0).to_numpy(), band


def pre_event_z(hourly: pd.DataFrame, m: EventModel, n_before: int) -> np.ndarray:
    """Abnormal return in each of the `n_before` bars before the anchor, in that
    bar's own standard deviations. Index 0 is the bar immediately before.

    The label's clock starts at the 8-K's acceptance. If the information reached
    the market earlier -- an earnings release crossing the wire before the filing
    -- these bars move more than the same bars before a no-event anchor do.

    Bar -1 is ambiguous for an in-session filing: t0 falls inside it, so it holds
    minutes on both sides of the acceptance. Bars -2 and earlier lie entirely
    before t0 and are the clean test.
    """
    if m.anchor < n_before:
        raise ValueError(f"only {m.anchor} bars precede the anchor; need {n_before}")
    bars = hourly.index[m.anchor - 1 - np.arange(n_before)]
    sd = np.sqrt(m.profile[m.slots.reindex(bars).to_numpy()])
    return m.ar.reindex(bars).to_numpy() / sd


def session_gaps(bars: pd.DataFrame) -> pd.Series:
    """The overnight return into each session -- its first trade over the previous
    session's last close -- indexed by session date. All of it happens before the
    session's first trade."""
    day = bars.index.normalize()
    first_open = bars["open"].groupby(day).first()
    last_close = bars["close"].groupby(day).last()
    return (first_open / last_close.shift(1) - 1.0).dropna()


def overnight_gap_z(hourly: pd.DataFrame, market_gaps: pd.Series, m: EventModel) -> float:
    """The abnormal overnight gap into the event's session, in standard deviations
    of the same gap over the estimation window.

    Gaps get their own market model rather than borrowing the hourly one: an
    overnight return is not an hour's return. A market-wide gap -- a CPI surprise
    before the open -- is therefore not held against the event.
    """
    gaps = session_gaps(hourly)
    est = m.window.normalize().unique()
    model = fit_market_model(gaps.reindex(est).dropna(), market_gaps)
    abnormal = abnormal_returns(gaps, market_gaps, model)
    day = hourly.index[m.anchor].normalize()
    return float(abnormal.get(day, np.nan) / abnormal.reindex(est).std())


# Commodity pools such as USO are typed "operating" by the SEC; their abnormal
# return against SPY is the commodity's price, not the filing's news.
FUND_SICS = frozenset({"6221"})


def _is_operating_company(client, cik: int) -> bool:
    """The SEC's own classification, less the commodity pools it types as operating."""
    sub = client.submissions(cik)
    return sub.get("entityType") == "operating" and str(sub.get("sic") or "") not in FUND_SICS


def _anchor_positions(bars: pd.DatetimeIndex, t0s) -> np.ndarray:
    """Position of every filing's first reactable bar, ascending."""
    found = (first_reactable_bar(bars, t) for t in t0s)
    return np.array(sorted(bars.get_loc(a) for a in found if a is not None), dtype=int)


def owned_horizon(anchors: np.ndarray, anchor: int, horizon: int) -> int:
    """The last bar this event owns: the one before the next filing's first bar.

    A later filing inside the window brings its own news, and a crossing after
    it cannot be credited to this event -- the hand-audit's EME case, where an
    officer filing was credited with the next morning's earnings gap. The event
    is censored there instead, the standard treatment for a competing event.
    Filings sharing this event's first bar are the same moment and do not compete.
    """
    later = anchors[anchors > anchor]
    return horizon if not len(later) else int(min(horizon, later.min() - anchor - 1))


def opening_bar_moved(
    hourly: pd.DataFrame, m: EventModel, t0: pd.Timestamp, threshold: float,
    market_gaps: pd.Series,
) -> bool:
    """Had the price already moved more than `threshold` sd at the open, before t0?

    Tested on the stretch that holds the open and lies wholly before t0. For a
    filing after the first bar that is the session's opening bar: for in-session
    earnings the release often reaches the market before the open while the 8-K
    is furnished later that morning, and 28.5% of those opening bars clear 2 sd
    against 4.0% in placebo windows. For a filing inside the first bar it is the
    overnight gap, previous close to the day's first trade, because the opening
    bar itself holds minutes on both sides of t0.

    One stretch per event keeps the chance of dropping an event by luck roughly
    level through the day; checking every earlier bar would drop late filings far
    more often than early ones. A day whose first bar is not 09:30 is not
    checked: its first trade may postdate t0.
    """
    open_pos = hourly.index.searchsorted(t0.normalize())
    if open_pos <= m.anchor - 2:
        z = pre_event_z(hourly, m, m.anchor - open_pos)[-1]
    elif hourly.index[open_pos].time() == SESSION_OPEN:
        z = overnight_gap_z(hourly, market_gaps, m)
    else:
        return False
    return bool(np.isfinite(z) and abs(z) > threshold)


def rows_for_ticker(
    client,
    cik: int,
    ticker: str,
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    market_returns: pd.Series,
    market_gaps: pd.Series,
    *,
    k: float,
    horizon: int,
    est_sessions: int,
    gap_sessions: int,
    start: str,
    quiet_open_z: float,
) -> tuple[list[dict], dict[str, int]]:
    """Labelled, featurised rows for one ticker's in-session events.

    The counter records every event that did not become a plain label: each
    rejection with its reason, and -- under keys starting "(kept)" -- events kept
    but censored early by a later filing.
    """
    rows: list[dict] = []
    counts: dict[str, int] = {}

    def count(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    events = _events(client, cik, start)
    operating = _is_operating_company(client, cik)
    anchors = _anchor_positions(hourly.index, events["t0"])

    for t0, items, accession, document in events.itertuples(index=False):
        if not (set(item_codes(items)) - NON_EVENT_ITEMS):
            count("no material item")
            continue
        if not in_session(t0):
            count("outside session")
            continue
        if not operating:
            count("not an operating company")
            continue
        try:
            features = build_features(t0, items, daily)
        except ValueError as exc:
            count("untradeable" if "not tradeable" in str(exc) else "short history")
            continue
        try:
            m = event_model(hourly, market_returns, t0, horizon, est_sessions, gap_sessions)
        except ValueError:
            count("no variance profile")
            continue
        if m is None:
            count("insufficient bars")
            continue
        if opening_bar_moved(hourly, m, t0, quiet_open_z, market_gaps):
            count("market moved at the open, before t0")
            continue
        # Last, because it is the one check that costs a request to EDGAR.
        if released_before(filing_text(client, cik, accession, document), t0.date()):
            count("press release out on an earlier day")
            continue

        owned = owned_horizon(anchors, m.anchor, horizon)
        if owned < horizon:
            count("(kept) censored early by a later filing")
        z = normalised_path(*event_segment(hourly, m, horizon))
        duration, observed = label_path(z, k, owned)
        rows.append(
            {"ticker": ticker, "t0": t0, "items": items,
             "duration_bars": duration, "observed": observed,
             **{name: f.value for name, f in features.items()}}
        )
    return rows, counts


def _events(client, cik: int, start: str) -> pd.DataFrame:
    ev = events_for_cik(client, cik, item=None, start=start)
    return ev[["t0", "items", "accession", "primary_document"]]


def main() -> int:
    """Build the in-session modelling dataset across every cached ticker.

        uv run python -m event_latency.dataset
    """
    import sys
    import time as _time
    from pathlib import Path

    import yaml

    from event_latency.edgar.client import EdgarClient
    from event_latency.edgar.events import listed_ciks
    from event_latency.prices.bars import daily_bars
    from event_latency.prices.intraday import hourly_bars

    cfg = yaml.safe_load(Path("config/config.yaml").read_text())
    lab, cache = cfg["label"], Path(cfg["intraday"]["cache_dir"])
    client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])

    spy = hourly_bars("SPY", cache, refresh=False)
    market_returns = spy.close.pct_change(fill_method=None).dropna()
    market_gaps = session_gaps(spy)

    have = {p.stem for p in cache.glob("*.parquet")}
    universe = listed_ciks(client).drop_duplicates("cik")
    universe = universe[universe.ticker.str.upper().isin(have)]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    universe = universe.head(limit) if limit else universe
    print(f"building from {len(universe):,} cached tickers", flush=True)

    rows, rejected, started = [], {}, _time.monotonic()
    for n, r in enumerate(universe.itertuples(), 1):
        try:
            hourly = hourly_bars(r.ticker, cache, refresh=False)
            daily = daily_bars(r.ticker, "data/raw/prices")
        except Exception:
            rejected["no prices"] = rejected.get("no prices", 0) + 1
            continue
        if len(hourly) < 3000:
            rejected["thin hourly history"] = rejected.get("thin hourly history", 0) + 1
            continue
        try:
            got, why = rows_for_ticker(
                client, r.cik, r.ticker, hourly, daily, market_returns, market_gaps,
                k=lab["k"], horizon=lab["horizon_bars"],
                est_sessions=lab["est_sessions"], gap_sessions=lab["gap_sessions"],
                start=lab["start"], quiet_open_z=lab["quiet_open_z"])
        except Exception as exc:
            rejected[f"ticker error: {type(exc).__name__}"] = (
                rejected.get(f"ticker error: {type(exc).__name__}", 0) + 1)
            continue
        rows += got
        for key, count in why.items():
            rejected[key] = rejected.get(key, 0) + count
        if n % 250 == 0:
            rate = n / (_time.monotonic() - started)
            print(f"  {n:>5}/{len(universe):,}  {len(rows):,} rows  "
                  f"eta {(len(universe)-n)/rate/60:.0f}m", flush=True)

    frame = pd.DataFrame(rows)
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "events_in_session.parquet")

    print(f"\n{len(frame):,} in-session events from {frame.ticker.nunique():,} tickers")
    print(f"observed {frame.observed.sum():,} ({frame.observed.mean():.1%}), "
          f"censored {(~frame.observed).sum():,}")
    print("rejections, and events kept but censored early:")
    for key, count in sorted(rejected.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>8,}  {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
