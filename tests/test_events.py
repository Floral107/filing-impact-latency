import pandas as pd

from event_latency.edgar.events import first_reactable_bar, first_reactable_session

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


BARS = pd.DatetimeIndex(
    [f"2024-03-0{d} {h}:30" for d in (6, 7) for h in (9, 10, 11, 12, 13, 14, 15)],
    tz="America/New_York")


def test_premarket_filing_takes_the_first_bar_of_that_session():
    got = first_reactable_bar(BARS, _t0("2024-03-06 07:01"))
    assert got == pd.Timestamp("2024-03-06 09:30", tz="America/New_York")


def test_in_session_filing_skips_the_bar_already_underway():
    """t0 at 11:15 falls inside the 10:30 bar, which holds pre-event prices."""
    got = first_reactable_bar(BARS, _t0("2024-03-06 11:15"))
    assert got == pd.Timestamp("2024-03-06 11:30", tz="America/New_York")


def test_after_close_filing_takes_the_next_session_open_bar():
    got = first_reactable_bar(BARS, _t0("2024-03-06 16:22"))
    assert got == pd.Timestamp("2024-03-07 09:30", tz="America/New_York")


def test_no_bar_left_returns_none():
    assert first_reactable_bar(BARS, _t0("2024-03-07 16:00")) is None


def test_a_filer_with_no_matching_8k_keeps_its_columns(monkeypatch):
    """`.apply` over an empty Series yields object dtype; pandas then treats the
    mask as column selection and returns a frame with NO columns. Silent, and it
    hits 29% of filers."""
    import pandas as pd
    from event_latency.edgar import events

    empty = pd.DataFrame({
        "form": pd.Series([], dtype=object),
        "items": pd.Series([], dtype=object),
        "accepted": pd.Series([], dtype="datetime64[ns, America/New_York]"),
        "accepted_is_placeholder": pd.Series([], dtype=bool),
    })
    monkeypatch.setattr(events, "filing_index", lambda c, cik: empty)

    got = events.events_for_cik(_Client(), 1, item="2.02")
    assert len(got) == 0
    assert "t0" in got.columns          # the whole point
