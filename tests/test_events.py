import pandas as pd

from event_latency.edgar.events import first_reactable_session

# a week of sessions: Mon-Fri, then the following Mon (weekend gap)
SESSIONS = pd.DatetimeIndex(["2024-03-04", "2024-03-05", "2024-03-06",
                             "2024-03-07", "2024-03-08", "2024-03-11"])


def _t0(stamp):
    return pd.Timestamp(stamp, tz="America/New_York")


def test_premarket_filing_reacts_the_same_day():
    assert first_reactable_session(SESSIONS, _t0("2024-03-06 07:15")) == pd.Timestamp("2024-03-06")


def test_in_session_filing_reacts_the_same_day():
    assert first_reactable_session(SESSIONS, _t0("2024-03-06 11:00")) == pd.Timestamp("2024-03-06")


def test_after_close_filing_reacts_the_next_session():
    """The common case: median Item 2.02 acceptance is 16:22 ET."""
    assert first_reactable_session(SESSIONS, _t0("2024-03-06 16:22")) == pd.Timestamp("2024-03-07")


def test_exactly_at_the_close_counts_as_after():
    assert first_reactable_session(SESSIONS, _t0("2024-03-06 16:00")) == pd.Timestamp("2024-03-07")


def test_friday_after_close_skips_the_weekend():
    assert first_reactable_session(SESSIONS, _t0("2024-03-08 16:30")) == pd.Timestamp("2024-03-11")


def test_saturday_filing_lands_on_monday():
    assert first_reactable_session(SESSIONS, _t0("2024-03-09 10:00")) == pd.Timestamp("2024-03-11")


def test_no_session_left_returns_none():
    assert first_reactable_session(SESSIONS, _t0("2024-03-11 16:30")) is None


class _Client:
    """filing_index is stubbed out; only the item filter is under test here."""


def test_item_none_means_no_filter_not_empty_string(monkeypatch):
    import pandas as pd
    from event_latency.edgar import events

    frame = pd.DataFrame({
        "form": ["8-K", "8-K", "10-Q"],
        "items": ["2.02,9.01", "5.02", ""],
        "accepted": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"], utc=True)
                      .tz_convert("America/New_York"),
        "accepted_is_placeholder": [False, False, False],
    })
    monkeypatch.setattr(events, "filing_index", lambda c, cik: frame)

    assert len(events.events_for_cik(_Client(), 1, item=None)) == 2   # both 8-Ks
    assert len(events.events_for_cik(_Client(), 1, item="2.02")) == 1
    assert len(events.events_for_cik(_Client(), 1, item="")) == 0     # the trap
