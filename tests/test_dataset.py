import numpy as np
import pandas as pd
import pytest

from event_latency.dataset import NON_EVENT_ITEMS, event_path, in_session, rows_for_ticker

ET = "America/New_York"


def _hourly(n_sessions=200, seed=0, shock=None):
    """Seven bars per session, flat prices plus noise."""
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2023-01-02", periods=n_sessions):
        idx += [d + pd.Timedelta(9.5 + s, "h") for s in range(7)]
    index = pd.DatetimeIndex(idx, tz=ET)
    close = 100.0 * np.cumprod(1 + rng.normal(0, 0.002, len(index)))
    if shock is not None:
        close[shock[0]:] *= shock[1]
    return pd.DataFrame({"close": close, "open": close, "high": close,
                         "low": close, "volume": 1e6}, index=index)


def _market(index):
    rng = np.random.default_rng(99)
    s = pd.Series(rng.normal(0, 0.001, len(index)), index=index)
    return s


def test_in_session_boundaries_are_half_open():
    assert in_session(pd.Timestamp("2024-03-06 09:30", tz=ET))
    assert in_session(pd.Timestamp("2024-03-06 15:59", tz=ET))
    assert not in_session(pd.Timestamp("2024-03-06 16:00", tz=ET))
    assert not in_session(pd.Timestamp("2024-03-06 09:29", tz=ET))


def test_event_path_is_normalised_so_it_starts_near_zero_without_a_shock():
    h = _hourly()
    mkt = _market(h.index).pct_change().fillna(0.0)
    t0 = h.index[150 * 7 + 2]
    z = event_path(h, mkt, t0, horizon=35, est_sessions=120, gap_sessions=10)
    assert z is not None and len(z) == 36
    assert z[0] < 3.0            # no impact: the first bar should not clear a band


def test_a_large_shock_at_t0_pushes_the_path_out_of_the_band():
    h = _hourly(shock=(150 * 7 + 3, 1.30))   # +30% from the bar after t0
    mkt = _market(h.index).pct_change().fillna(0.0)
    t0 = h.index[150 * 7 + 2]
    z = event_path(h, mkt, t0, horizon=35, est_sessions=120, gap_sessions=10)
    assert z.max() > 5.0


def test_event_path_returns_none_when_history_is_too_short():
    h = _hourly(n_sessions=60)
    mkt = _market(h.index).pct_change().fillna(0.0)
    t0 = h.index[30 * 7]
    assert event_path(h, mkt, t0, horizon=35, est_sessions=120, gap_sessions=10) is None


def test_event_path_returns_none_when_the_horizon_runs_off_the_end():
    h = _hourly()
    mkt = _market(h.index).pct_change().fillna(0.0)
    t0 = h.index[-3]
    assert event_path(h, mkt, t0, horizon=35, est_sessions=120, gap_sessions=10) is None


def test_9_01_and_5_07_are_not_treated_as_events():
    assert NON_EVENT_ITEMS == {"9.01", "5.07"}


# --- rows_for_ticker rejection accounting ---------------------------------

class _Client:
    """Stands in for EdgarClient; rows_for_ticker only reads events from it."""


def _stub_events(monkeypatch, pairs):
    import event_latency.dataset as ds
    frame = pd.DataFrame({"t0": [p[0] for p in pairs], "items": [p[1] for p in pairs]})
    monkeypatch.setattr(ds, "_events", lambda c, cik, start: (frame["t0"], frame["items"]))


def test_outside_session_events_are_rejected_and_counted(monkeypatch):
    """They are not dropped silently -- unobservable latency is a stated reason."""
    _stub_events(monkeypatch, [
        (pd.Timestamp("2024-03-06 16:22", tz=ET), "2.02"),
        (pd.Timestamp("2024-03-06 07:01", tz=ET), "2.02"),
    ])
    h = _hourly()
    rows, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01")
    assert rows == []
    assert rejected == {"outside session": 2}


def test_an_attachment_only_filing_is_rejected_before_any_price_work(monkeypatch):
    _stub_events(monkeypatch, [(pd.Timestamp("2024-03-06 11:15", tz=ET), "9.01")])
    h = _hourly()
    rows, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01")
    assert rows == [] and rejected == {"no material item": 1}


def test_every_rejection_carries_a_reason(monkeypatch):
    """Silent drops are how a sample quietly becomes unrepresentative."""
    _stub_events(monkeypatch, [
        (pd.Timestamp("2024-03-06 11:15", tz=ET), "9.01"),
        (pd.Timestamp("2024-03-06 16:22", tz=ET), "2.02"),
    ])
    h = _hourly()
    _, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01")
    assert sum(rejected.values()) == 2
    assert all(isinstance(r, str) and r for r in rejected)


# --- the clock check: movement before t0 ------------------------------------

def test_pre_event_z_picks_up_a_move_two_bars_before_the_anchor():
    """A +5% jump in bar -2 lies wholly before t0. The check must see it there,
    and nowhere else."""
    from event_latency.dataset import event_model, pre_event_z

    anchor = 150 * 7 + 3
    h = _hourly(shock=(anchor - 2, 1.05))
    m = event_model(h, _market(h.index), h.index[anchor], horizon=35,
                    est_sessions=120, gap_sessions=10)
    assert m.anchor == anchor
    z = pre_event_z(h, m, n_before=3)
    assert abs(z[1]) > 10
    assert abs(z[0]) < 4 and abs(z[2]) < 4


def test_pre_event_z_uses_the_standard_deviation_of_each_bars_own_slot():
    """The same 2% move is half a sd in the overnight slot and two sd in the
    last slot of the session -- bars are not exchangeable."""
    from event_latency.dataset import EventModel, pre_event_z

    idx = pd.DatetimeIndex(["2024-03-05 15:30", "2024-03-06 09:30", "2024-03-06 10:30"], tz=ET)
    hourly = pd.DataFrame({"close": [1.0, 1.0, 1.0]}, index=idx)
    profile = np.array([0.04**2, 0, 0, 0, 0, 0, 0.01**2])
    m = EventModel(anchor=2, ar=pd.Series([0.02, 0.02, 0.0], index=idx),
                   profile=profile, slots=pd.Series([6, 0, 1], index=idx))
    z = pre_event_z(hourly, m, n_before=2)
    assert z[0] == pytest.approx(0.5)
    assert z[1] == pytest.approx(2.0)


def test_pre_event_z_refuses_to_read_before_the_start_of_the_data():
    from event_latency.dataset import EventModel, pre_event_z

    idx = pd.DatetimeIndex(["2024-03-06 09:30", "2024-03-06 10:30"], tz=ET)
    m = EventModel(anchor=1, ar=pd.Series([0.0, 0.0], index=idx),
                   profile=np.ones(7), slots=pd.Series([0, 1], index=idx))
    with pytest.raises(ValueError, match="precede the anchor"):
        pre_event_z(pd.DataFrame({"close": [1.0, 1.0]}, index=idx), m, n_before=3)
