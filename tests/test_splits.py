import numpy as np
import pandas as pd
import pytest

from event_latency.eval.splits import DEFAULT_PURGE, session_dates, walk_forward

ET = "America/New_York"


def _events(n_days=400, seed=0):
    """Uneven numbers of in-session events per business day, in time order."""
    rng = np.random.default_rng(seed)
    stamps = []
    for day in pd.bdate_range("2024-01-02", periods=n_days):
        for _ in range(int(rng.integers(1, 12))):
            minutes = int(rng.integers(0, 240))
            stamps.append(day + pd.Timedelta(11, "h") + pd.Timedelta(minutes, "m"))
    return pd.Series(pd.DatetimeIndex(sorted(stamps)).tz_localize(ET))


T0 = _events()
DATES = session_dates(T0)
FOLDS = walk_forward(T0, n_folds=5, initial_frac=0.3)


def test_no_calendar_date_is_split_between_train_and_test():
    """Same-day events move together; one side must not see the other's siblings."""
    for train, test in FOLDS:
        assert not set(DATES.iloc[train]) & set(DATES.iloc[test])


def test_every_training_event_precedes_its_test_fold_by_more_than_the_purge():
    """A label reads five sessions ahead, so it must not reach the test period."""
    for train, test in FOLDS:
        assert DATES.iloc[train].max() < DATES.iloc[test].min() - DEFAULT_PURGE


def test_the_purge_actually_removes_events_that_exist():
    """A purge that never drops anything would pass the test above vacuously."""
    for train, test in FOLDS:
        start = DATES.iloc[test].min()
        gap = np.flatnonzero(((DATES >= start - DEFAULT_PURGE) & (DATES < start)).to_numpy())
        assert len(gap) > 0
        assert not set(gap) & set(train)


def test_test_folds_are_disjoint_and_cover_everything_after_the_first_boundary():
    tests = [set(test) for _, test in FOLDS]
    assert sum(len(t) for t in tests) == len(set().union(*tests))
    first = DATES.iloc[FOLDS[0][1]].min()
    assert set().union(*tests) == set(np.flatnonzero((DATES >= first).to_numpy()))


def test_test_folds_run_forward_in_time():
    starts = [DATES.iloc[test].min() for _, test in FOLDS]
    assert starts == sorted(starts)


def test_the_training_window_only_ever_expands():
    for (earlier, _), (later, _) in zip(FOLDS, FOLDS[1:]):
        assert set(earlier) <= set(later)


def test_test_folds_are_roughly_balanced_in_events():
    sizes = [len(test) for _, test in FOLDS]
    assert max(sizes) < 2 * min(sizes)


def test_utc_timestamps_land_on_their_et_session_date():
    """01:30 UTC on the 5th is 20:30 ET on the 4th. Stripping would say the 5th."""
    got = session_dates(pd.Series([pd.Timestamp("2024-03-05 01:30", tz="UTC")]))
    assert got.iloc[0] == pd.Timestamp("2024-03-04")


def test_too_few_dates_for_the_folds_raises():
    few = pd.Series(pd.DatetimeIndex(["2024-01-02 11:00"] * 5 + ["2024-01-03 11:00"] * 5,
                                     tz=ET))
    with pytest.raises(ValueError):
        walk_forward(few, n_folds=5, initial_frac=0.3)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError, match="n_folds"):
        walk_forward(T0, n_folds=0)
    with pytest.raises(ValueError, match="initial_frac"):
        walk_forward(T0, initial_frac=1.0)
