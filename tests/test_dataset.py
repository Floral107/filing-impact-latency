import numpy as np
import pandas as pd
import pytest

from event_latency.dataset import NON_EVENT_ITEMS, event_path, in_session, primary_item, rows_for_ticker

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


def _gaps(index):
    """SPY's overnight gaps on the same calendar: small and independent."""
    days = index.normalize().unique()
    return pd.Series(np.random.default_rng(98).normal(0, 0.002, len(days)), index=days)


def _gapped(gaps, seed=0):
    """Hourly bars whose only large moves are the overnight gaps given, one per session."""
    rng = np.random.default_rng(seed)
    rows, price = [], 100.0
    for d, gap in zip(pd.bdate_range("2023-01-02", periods=len(gaps)), gaps):
        price *= 1 + gap
        for s in range(7):
            opened = price
            price *= 1 + rng.normal(0, 0.002)
            rows.append((d + pd.Timedelta(9.5 + s, "h"), opened, price))
    ts, opens, closes = zip(*rows)
    return pd.DataFrame({"open": opens, "close": closes, "high": closes, "low": closes,
                         "volume": 1e6}, index=pd.DatetimeIndex(ts, tz=ET))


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
    """Stands in for EdgarClient: events are stubbed below; the filer's SEC
    classification is read from here."""

    def __init__(self, entity="operating", sic="2834", document=None):
        self.entity, self.sic = entity, sic
        self.document = document or "<html>" + "The Company furnishes an exhibit. " * 10

    def submissions(self, cik):
        return {"entityType": self.entity, "sic": self.sic}

    def fetch(self, url, validate):
        validate(self.document)
        return self.document


def _stub_events(monkeypatch, pairs):
    import event_latency.dataset as ds
    frame = pd.DataFrame({"t0": [p[0] for p in pairs], "items": [p[1] for p in pairs],
                          "accession": "0000000000-24-000001", "primary_document": "d8k.htm"})
    monkeypatch.setattr(ds, "_events", lambda c, cik, start: frame)


def test_outside_session_events_are_rejected_and_counted(monkeypatch):
    """They are not dropped silently -- unobservable latency is a stated reason."""
    _stub_events(monkeypatch, [
        (pd.Timestamp("2024-03-06 16:22", tz=ET), "2.02"),
        (pd.Timestamp("2024-03-06 07:01", tz=ET), "2.02"),
    ])
    h = _hourly()
    rows, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index), _gaps(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01", quiet_open_z=2.0)
    assert rows == []
    assert rejected == {"outside session": 2}


def test_an_attachment_only_filing_is_rejected_before_any_price_work(monkeypatch):
    _stub_events(monkeypatch, [(pd.Timestamp("2024-03-06 11:15", tz=ET), "9.01")])
    h = _hourly()
    rows, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index), _gaps(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01", quiet_open_z=2.0)
    assert rows == [] and rejected == {"no material item": 1}


def test_every_rejection_carries_a_reason(monkeypatch):
    """Silent drops are how a sample quietly becomes unrepresentative."""
    _stub_events(monkeypatch, [
        (pd.Timestamp("2024-03-06 11:15", tz=ET), "9.01"),
        (pd.Timestamp("2024-03-06 16:22", tz=ET), "2.02"),
    ])
    h = _hourly()
    _, rejected = rows_for_ticker(
        _Client(), 1, "AAA", h, pd.DataFrame(), _market(h.index), _gaps(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10, start="2023-01-01", quiet_open_z=2.0)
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
                   profile=profile, slots=pd.Series([6, 0, 1], index=idx), window=idx)
    z = pre_event_z(hourly, m, n_before=2)
    assert z[0] == pytest.approx(0.5)
    assert z[1] == pytest.approx(2.0)


def test_pre_event_z_refuses_to_read_before_the_start_of_the_data():
    from event_latency.dataset import EventModel, pre_event_z

    idx = pd.DatetimeIndex(["2024-03-06 09:30", "2024-03-06 10:30"], tz=ET)
    m = EventModel(anchor=1, ar=pd.Series([0.0, 0.0], index=idx),
                   profile=np.ones(7), slots=pd.Series([0, 1], index=idx), window=idx)
    with pytest.raises(ValueError, match="precede the anchor"):
        pre_event_z(pd.DataFrame({"close": [1.0, 1.0]}, index=idx), m, n_before=3)


# --- sample cleaning: competing filings, a moved open, non-operating filers ---

def test_owned_horizon_stops_at_the_bar_before_the_next_filing():
    from event_latency.dataset import owned_horizon

    anchors = np.array([100, 105, 200])
    assert owned_horizon(anchors, 100, 35) == 4        # next filing's first bar is 105
    assert owned_horizon(anchors, 105, 35) == 35       # the one at 200 is beyond the window
    assert owned_horizon(anchors, 200, 35) == 35       # nothing later


def test_a_filing_in_the_same_bar_does_not_compete():
    from event_latency.dataset import owned_horizon

    assert owned_horizon(np.array([100, 100, 120]), 100, 35) == 19


def _late_morning(h, session=150):
    """11:15 on `session`: the 10:30 bar contains it, so the 09:30 open is wholly before."""
    return h.index[session * 7 + 1] + pd.Timedelta(45, "m")


def test_a_move_at_the_open_before_a_late_morning_filing_is_caught():
    from event_latency.dataset import event_model, opening_bar_moved

    h = _hourly(shock=(150 * 7, 1.05))                 # +5% in the session's opening bar
    t0 = _late_morning(h)
    m = event_model(h, _market(h.index), t0, 35, 120, 10)
    assert m.anchor == 150 * 7 + 2
    assert opening_bar_moved(h, m, t0, 2.0, _gaps(h.index))


def test_a_quiet_open_passes():
    from event_latency.dataset import event_model, opening_bar_moved

    h = _hourly()
    t0 = _late_morning(h)
    m = event_model(h, _market(h.index), t0, 35, 120, 10)
    assert not opening_bar_moved(h, m, t0, 2.0, _gaps(h.index))


def _first_hour(h, session=150):
    return h.index[session * 7] + pd.Timedelta(15, "m")             # 09:45


def test_a_gap_at_the_open_before_a_first_hour_filing_is_caught():
    """The opening bar holds minutes on both sides of a 09:45 filing, but the
    overnight gap is wholly before it -- where a pre-market release shows."""
    from event_latency.dataset import event_model, opening_bar_moved

    h = _hourly(shock=(150 * 7, 1.05))                 # +5% from the day's first trade
    t0 = _first_hour(h)
    m = event_model(h, _market(h.index), t0, 35, 120, 10)
    assert m.anchor == 150 * 7 + 1
    assert opening_bar_moved(h, m, t0, 2.0, _gaps(h.index))


def test_a_quiet_gap_before_a_first_hour_filing_passes():
    from event_latency.dataset import event_model, opening_bar_moved

    h = _gapped(np.random.default_rng(1).normal(0, 0.004, 200))
    t0 = _first_hour(h)
    assert not opening_bar_moved(h, event_model(h, _market(h.index), t0, 35, 120, 10), t0, 2.0,
                                 _gaps(h.index))


def test_a_market_wide_gap_is_not_held_against_the_stock():
    """A stock gapping with the market -- a CPI surprise -- is not the filing's news."""
    from event_latency.dataset import event_model, opening_bar_moved, session_gaps

    rng = np.random.default_rng(3)
    market = rng.normal(0, 0.004, 200)
    market[150] = 0.05
    h = _gapped(market + rng.normal(0, 0.001, 200))    # beta one on the gap
    t0 = _first_hour(h)
    m = event_model(h, _market(h.index), t0, 35, 120, 10)
    assert not opening_bar_moved(h, m, t0, 2.0, session_gaps(_gapped(market, seed=1)))


def test_a_day_without_a_0930_bar_is_not_checked():
    """The first trade of a thin stock can come after a 09:45 filing."""
    from event_latency.dataset import event_model, opening_bar_moved

    h = _hourly(shock=(150 * 7, 1.05)).drop(index=_hourly().index[150 * 7])
    t0 = _first_hour(_hourly())
    m = event_model(h, _market(h.index), t0, 35, 120, 10)
    assert not opening_bar_moved(h, m, t0, 2.0, _gaps(h.index))


def _daily_for(h):
    """Daily bars covering the hourly history, enough for the price features."""
    first = h.index[0].tz_localize(None).normalize() - pd.Timedelta(400, "D")
    idx = pd.bdate_range(first, h.index[-1].tz_localize(None).normalize())
    close = 100.0 * np.cumprod(1 + np.random.default_rng(5).normal(0, 0.01, len(idx)))
    return pd.DataFrame({"close": close, "volume": 1e6}, index=idx)


def _two_filings_same_day(monkeypatch, h):
    first = _late_morning(h)                                 # first bar 11:30
    second = h.index[150 * 7 + 4] + pd.Timedelta(45, "m")    # 14:15, first bar 14:30
    _stub_events(monkeypatch, [(first, "2.02"), (second, "2.02")])
    return rows_for_ticker(
        _Client(), 1, "AAA", h, _daily_for(h), _market(h.index), _gaps(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10,
        start="2023-01-01", quiet_open_z=2.0)


def test_a_later_filing_censors_the_earlier_event_at_the_bar_before_it(monkeypatch):
    """The second filing's first bar is three bars after the first's, so the
    first event owns bars 0..2 and is censored at 2."""
    rows, counts = _two_filings_same_day(monkeypatch, _hourly())
    assert (rows[0]["duration_bars"], rows[0]["observed"]) == (2, False)
    assert rows[1]["duration_bars"] == 35
    assert counts == {"(kept) censored early by a later filing": 1}


def test_an_event_that_resolves_before_the_next_filing_keeps_its_label(monkeypatch):
    rows, _ = _two_filings_same_day(monkeypatch, _hourly(shock=(150 * 7 + 2, 1.30)))
    assert (rows[0]["duration_bars"], rows[0]["observed"]) == (0, True)


def test_a_non_operating_filer_is_rejected_and_counted(monkeypatch):
    """Closed-end funds are typed "other"; commodity pools like USO are typed
    "operating" and only their SIC code gives them away."""
    h = _hourly()
    _stub_events(monkeypatch, [(_late_morning(h), "2.02")])
    for client in (_Client(entity="other"), _Client(sic="6221")):
        rows, counts = rows_for_ticker(
            client, 1, "AAA", h, _daily_for(h), _market(h.index), _gaps(h.index),
            k=3.49, horizon=35, est_sessions=120, gap_sessions=10,
            start="2023-01-01", quiet_open_z=2.0)
        assert rows == [] and counts == {"not an operating company": 1}


def test_a_filing_whose_press_release_went_out_the_day_before_is_dropped(monkeypatch):
    """FCF's pattern: results released after one close, 8-K accepted at 09:42 next day."""
    h = _hourly()
    t0 = _late_morning(h)
    _stub_events(monkeypatch, [(t0, "2.02")])
    day_before = h.index[149 * 7].strftime("%B %d, %Y")
    client = _Client(document=f"<p>On {day_before}, the Company issued a press release "
                              "announcing its results for the quarter.</p>" + " " * 200)
    rows, counts = rows_for_ticker(
        client, 1, "AAA", h, _daily_for(h), _market(h.index), _gaps(h.index),
        k=3.49, horizon=35, est_sessions=120, gap_sessions=10,
        start="2023-01-01", quiet_open_z=2.0)
    assert rows == [] and counts == {"press release out on an earlier day": 1}


def test_primary_item_skips_the_attachment_marker():
    assert primary_item("9.01,2.02") == "2.02"
    assert primary_item("7.01,9.01") == "7.01"
    assert primary_item("9.01") == "other"
    assert primary_item("") == "other"
