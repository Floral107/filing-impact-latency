"""Feature builders. Every one reads history through `pit.before`.

Scoped to the sample Phase 2 actually produced -- roughly 400-600 observed
in-session latencies -- not the ~160,000 events Phase 1 counted. That supports
on the order of 10-15 features before overfitting, so this is a deliberate
shortlist rather than the full four-group inventory.

Two groups are free of leak risk by construction, because they come from the
event itself and are known exactly at t0: the filing's item codes and the clock.
Everything touching prices goes through `before`, and reports the moment its data
became known via `last_known`.

**Deliberately not built.** Lazy Prices textual novelty (Cohen, Malloy & Nguyen
2020) and Loughran-McDonald dictionary counts both need the filing documents
fetched and parsed. That is substantial work, and with ~500 observed events text
features would near-certainly overfit. Market cap is also skipped: a point-in-time
value needs shares outstanding from XBRL, and at this sample size it is largely
collinear with dollar volume.

Hypotheses, so the Phase 5 sign checks have something to test against:

  item codes        impact latency plausibly differs sharply by announcement type
  hour_of_day       news arriving late has less session left to be absorbed in
  is_friday         DellaVigna & Pollet (2009): Friday announcements show a 15%
                    weaker immediate and 70% stronger delayed response
  runup_*           pre-announcement drift means the market already knew some of
                    it, so less remains to arrive after t0 -> faster resolution
  abnormal_volume   elevated pre-event volume is the same anticipation channel
  realised_vol      a noisier stock needs a larger move to clear its own band, so
                    resolution should look slower
  dollar_volume     Hong, Lim & Stein (2000): thinner, less-covered names diffuse
                    information more slowly
"""

from __future__ import annotations

import math

import pandas as pd

from event_latency.edgar.filings import item_codes
from event_latency.features.pit import Feature, assert_point_in_time, before, last_known

# The five most common material items. 9.01 is an attachment marker, not an
# event; 5.07 (shareholder votes) is frequent but not price-moving.
TRACKED_ITEMS = ("2.02", "7.01", "8.01", "5.02", "1.01")

# The columns a model sees, named explicitly so a new dataset column can never
# become a feature by accident -- the point-in-time guarantee rests on every
# feature having come through `build`. `in_session` is left out: the dataset is
# in-session only, so it is constant there.
MODEL_FEATURES = tuple(f"item_{c.replace('.', '_')}" for c in TRACKED_ITEMS) + (
    "n_items", "hour_of_day", "day_of_week", "is_friday",
    "runup_5d", "runup_20d", "abnormal_volume", "realised_vol_20d", "log_dollar_volume",
)


def event_features(t0: pd.Timestamp, items: str) -> dict[str, Feature]:
    """From the filing itself. Known exactly at t0, so no slicing is needed."""
    codes = set(item_codes(items))
    feats = {
        f"item_{code.replace('.', '_')}": Feature(float(code in codes), t0)
        for code in TRACKED_ITEMS
    }
    feats["n_items"] = Feature(float(len(codes)), t0)
    feats["hour_of_day"] = Feature(t0.hour + t0.minute / 60.0, t0)
    feats["in_session"] = Feature(float(9.5 <= t0.hour + t0.minute / 60.0 < 16.0), t0)
    feats["day_of_week"] = Feature(float(t0.dayofweek), t0)
    feats["is_friday"] = Feature(float(t0.dayofweek == 4), t0)
    return feats


def price_features(bars: pd.DataFrame, t0: pd.Timestamp) -> dict[str, Feature]:
    """From daily bars strictly before t0. Raises if history is too short.

    Daily rather than hourly: these are firm characteristics, and 60+ sessions of
    daily history is both more stable and more available than the equivalent
    intraday window.
    """
    past = before(bars, t0)
    if len(past) < 60:
        raise ValueError(f"only {len(past)} sessions before t0; need >=60")

    source = last_known(past)
    close, volume = past["close"], past["volume"]
    returns = close.pct_change(fill_method=None).dropna()
    dollar = (close * volume).tail(20)

    recent_vol = volume.tail(5).mean()
    baseline_vol = volume.tail(60).mean()

    # Raise rather than emit NaN. Zero volume across the baseline means the name
    # was not trading, so it has no latency to measure -- and a silent NaN would
    # be imputed or dropped somewhere downstream without ever being counted.
    if not baseline_vol > 0 or not dollar.median() > 0:
        raise ValueError("no traded volume before t0; the name is not tradeable")

    return {
        "runup_5d": Feature(float(close.iloc[-1] / close.iloc[-6] - 1.0), source),
        "runup_20d": Feature(float(close.iloc[-1] / close.iloc[-21] - 1.0), source),
        "abnormal_volume": Feature(float(recent_vol / baseline_vol), source),
        "realised_vol_20d": Feature(float(returns.tail(20).std(ddof=1)), source),
        "log_dollar_volume": Feature(float(math.log(dollar.median())), source),
    }


def build(t0: pd.Timestamp, items: str, bars: pd.DataFrame) -> dict[str, Feature]:
    """The full feature set for one event, checked against t0 before it escapes."""
    feats = {**event_features(t0, items), **price_features(bars, t0)}
    assert_point_in_time(feats, t0)
    return feats


def to_frame(rows: list[dict[str, Feature]]) -> pd.DataFrame:
    """Feature dicts -> a plain numeric frame, dropping the source timestamps."""
    return pd.DataFrame([{k: f.value for k, f in row.items()} for row in rows])
