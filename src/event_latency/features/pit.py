"""Point-in-time guards. Nothing here computes a feature; this is the chokepoint.

The label is built from prices after t0. One feature that reads across t0 makes
the whole result meaningless, and it never fails loudly -- it shows up as
suspiciously good performance. So every feature reads history through `before`,
and the assembled set is checked by `assert_point_in_time`.

**A timestamp is not when the data became known.** This is the trap the module
exists for. A daily bar stamped 2024-03-06 covers that entire session and is only
complete at the 16:00 close. An hourly bar stamped 10:30 covers 10:30-11:30 and is
complete at 11:30. Comparing the raw stamp against t0 therefore admits the very bar
that contains the reaction. `known_after` is the offset from stamp to completion:

    naive (daily) index  -> 16:00 ET on that session
    aware (hourly) index -> one hour after the stamp

The final 30-minute bar of a session is treated as if it took the full hour, which
excludes it slightly early. Conservative is the right direction for leakage.

**And a timezone is not optional.** Daily bars are tz-naive; hourly bars and t0
are tz-aware ET. The tempting fix is to strip the tz, which shifts by 4-5 hours and
by a *different* amount in summer and winter. Naive stamps are read as ET; a naive
t0 against an aware index is refused rather than guessed, because inferring a
missing timezone is inventing data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

ET = "America/New_York"
DAILY_KNOWN_AFTER = pd.Timedelta(hours=16)    # session close, ET
INTRADAY_KNOWN_AFTER = pd.Timedelta(hours=1)  # an hourly bar completes an hour on


@dataclass(frozen=True)
class Feature:
    """A feature value and the moment the data behind it became known."""

    value: float
    source_ts: pd.Timestamp


def _as_et(ts) -> pd.Timestamp:
    """An instant in ET. A naive stamp is read as an ET wall-clock time."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize(ET) if ts.tz is None else ts.tz_convert(ET)


def before(obj: pd.Series | pd.DataFrame, t0, known_after: pd.Timedelta | None = None):
    """Rows whose data was fully known strictly before `t0`.

    The only sanctioned way to read history. `known_after` defaults to the
    session close for a naive (daily) index and one hour for an aware (intraday)
    one -- pass it explicitly for any other bar size.
    """
    index = obj.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"expected a DatetimeIndex, got {type(index).__name__}")

    cut = pd.Timestamp(t0)
    if index.tz is not None and cut.tz is None:
        raise ValueError(
            "t0 is timezone-naive but the index is timezone-aware; refusing to "
            "guess a timezone. Pass t0 as an aware Timestamp."
        )
    if known_after is None:
        known_after = INTRADAY_KNOWN_AFTER if index.tz is not None else DAILY_KNOWN_AFTER

    known_at = index + known_after
    if index.tz is None:
        known_at = known_at.tz_localize(ET)
    return obj[known_at < _as_et(cut)]


def last_known(obj: pd.Series | pd.DataFrame, known_after: pd.Timedelta | None = None):
    """When the most recent row in `obj` became known.

    The source timestamp a feature built from `obj` should report. Shares
    `before`'s defaults so the two cannot drift apart.
    """
    if obj.empty:
        raise ValueError("cannot take the source timestamp of an empty slice")
    index = obj.index
    if known_after is None:
        known_after = INTRADAY_KNOWN_AFTER if index.tz is not None else DAILY_KNOWN_AFTER
    return _as_et(index.max() + known_after)


def assert_point_in_time(features: Mapping[str, Feature], t0) -> None:
    """Raise if any feature was built from data later than `t0`.

    `<= t0` is allowed here, unlike in `before`: the attributes of the event
    itself -- its timestamp, form type, item codes, filing text -- are known
    exactly at t0 and are legitimate features.
    """
    cut = _as_et(t0)
    leaked = {
        name: f.source_ts
        for name, f in features.items()
        if _as_et(f.source_ts) > cut
    }
    if leaked:
        raise ValueError(
            f"features read past t0={t0}: "
            + ", ".join(f"{n} sourced {ts}" for n, ts in sorted(leaked.items()))
        )
