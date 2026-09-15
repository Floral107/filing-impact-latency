"""Walk-forward splits for event data, purged at every boundary.

Phase 4 scored models on a single 75/25 cut by row position. That cut has two
leaks, and each needs its own guard:

**1. Future -> past, through the label.** An event's label is built from the
prices of the next `horizon` bars -- five sessions. A training event filed two days
before the boundary therefore has a target partly made of test-period prices. The
fix is to *purge* training events whose label window can reach the boundary
(Lopez de Prado, *Advances in Financial Machine Learning*, 2018, ch. 7).

**2. Same day, different tickers.** In-session events average ~9.5 per trading
day, and a market-wide move shifts all of them together. Cutting by row can put
half of a day on each side, so the model is scored on events whose same-day
siblings it trained on. Folds are therefore cut between calendar dates, never
inside one. The same dependence means events are not independent draws when
computing uncertainty either -- `metrics.cluster_bootstrap` resamples days.

The window expands: each fold trains on everything before it, minus the purge.
Because training only ever precedes the test fold, the post-test *embargo* that
guards k-fold designs (training on both sides) is not needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ET = "America/New_York"
# Five sessions span at most ~8 calendar days (a weekend plus a holiday, e.g.
# Christmas week). Ten is the margin; purging slightly too much only costs events.
DEFAULT_PURGE = pd.Timedelta(10, "D")


def session_dates(t0) -> pd.Series:
    """The ET calendar date of each timestamp -- converted, never stripped."""
    ts = pd.to_datetime(pd.Series(t0)).reset_index(drop=True)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(ET).dt.tz_localize(None)
    return ts.dt.normalize()


def walk_forward(
    t0,
    n_folds: int = 5,
    initial_frac: float = 0.3,
    purge: pd.Timedelta = DEFAULT_PURGE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds as (train, test) positional index arrays.

    The first `initial_frac` of events is training-only. The rest is cut into
    `n_folds` test blocks of roughly equal event count, each boundary snapped to
    a calendar date so that no day is split between train and test.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if not 0 < initial_frac < 1:
        raise ValueError(f"initial_frac must be in (0,1), got {initial_frac}")

    dates = session_dates(t0)
    per_day = dates.value_counts().sort_index()
    # share of events strictly before each date; a boundary is the first date
    # at which that share reaches the fold's target
    before = (per_day.cumsum() - per_day).to_numpy() / len(dates)
    targets = initial_frac + (1 - initial_frac) * np.arange(n_folds) / n_folds
    positions = np.searchsorted(before, targets, side="left").clip(max=len(per_day) - 1)
    starts = per_day.index[positions]
    if starts.has_duplicates:
        raise ValueError(
            f"only {len(per_day)} distinct dates; too few to cut {n_folds} folds"
        )

    ends = list(starts[1:]) + [dates.max() + pd.Timedelta(1, "D")]
    folds = []
    for start, end in zip(starts, ends):
        test = np.flatnonzero(((dates >= start) & (dates < end)).to_numpy())
        train = np.flatnonzero((dates < start - purge).to_numpy())
        if not len(train) or not len(test):
            raise ValueError(
                f"empty fold starting {start.date()}: widen initial_frac or shorten purge"
            )
        folds.append((train, test))
    return folds
