import pandas as pd
import pytest

from event_latency.features.pit import Feature, assert_point_in_time, before

ET = "America/New_York"


def _hourly(n=7, start="2024-03-06 09:30"):
    return pd.Series(range(n), index=pd.date_range(start, periods=n, freq="h", tz=ET))


def _daily(n=6, start="2024-03-01"):
    return pd.Series(range(n), index=pd.bdate_range(start, periods=n))


# --- the bar containing t0 must not be readable ---------------------------

def test_the_hourly_bar_still_underway_at_t0_is_excluded():
    """t0 = 11:15 sits inside the 10:30 bar, which only completes at 11:30."""
    got = before(_hourly(), pd.Timestamp("2024-03-06 11:15", tz=ET))
    assert got.index.max() == pd.Timestamp("2024-03-06 09:30", tz=ET)


def test_an_hourly_bar_completing_exactly_at_t0_is_excluded():
    got = before(_hourly(), pd.Timestamp("2024-03-06 10:30", tz=ET))
    assert len(got) == 0                      # the 09:30 bar completes at 10:30


def test_a_premarket_t0_cannot_see_that_days_daily_bar():
    """The session has not happened yet, let alone closed."""
    got = before(_daily(), pd.Timestamp("2024-03-06 07:01", tz=ET))
    assert got.index.max() == pd.Timestamp("2024-03-05")


def test_an_after_close_t0_can_see_that_days_daily_bar():
    """16:22 is past the 16:00 close, so the session is complete and known.
    Excluding it would discard legitimate information."""
    got = before(_daily(), pd.Timestamp("2024-03-06 16:22", tz=ET))
    assert got.index.max() == pd.Timestamp("2024-03-06")


def test_an_in_session_t0_cannot_see_that_days_daily_bar():
    got = before(_daily(), pd.Timestamp("2024-03-06 11:15", tz=ET))
    assert got.index.max() == pd.Timestamp("2024-03-05")


# --- timezone handling ----------------------------------------------------

def test_naive_index_is_converted_not_stripped():
    """00:30 UTC on the 6th is 19:30 ET on the 5th, so the 5th's session is
    readable and the 6th's is not. Stripping the tz would invert this."""
    got = before(_daily(), pd.Timestamp("2024-03-06 00:30", tz="UTC"))
    assert got.index.max() == pd.Timestamp("2024-03-05")


def test_naive_t0_against_an_aware_index_is_refused_not_guessed():
    with pytest.raises(ValueError, match="refusing to guess a timezone"):
        before(_hourly(), pd.Timestamp("2024-03-06 11:15"))


def test_a_non_datetime_index_is_rejected():
    with pytest.raises(TypeError, match="expected a DatetimeIndex"):
        before(pd.Series([1, 2, 3]), pd.Timestamp("2024-03-06", tz=ET))


def test_an_explicit_known_after_overrides_the_default():
    """5-minute bars complete far sooner than the hourly default assumes."""
    got = before(_hourly(), pd.Timestamp("2024-03-06 11:15", tz=ET),
                 known_after=pd.Timedelta(minutes=5))
    assert got.index.max() == pd.Timestamp("2024-03-06 10:30", tz=ET)


# --- the assertion --------------------------------------------------------

def test_the_events_own_attributes_are_allowed_at_exactly_t0():
    t0 = pd.Timestamp("2024-03-06 11:15", tz=ET)
    assert_point_in_time({"item_2_02": Feature(1.0, t0)}, t0)


def test_a_naive_source_timestamp_is_handled_not_crashed_on():
    t0 = pd.Timestamp("2024-03-06 11:15", tz=ET)
    assert_point_in_time({"prior_close": Feature(1.0, pd.Timestamp("2024-03-05"))}, t0)


def test_a_deliberate_leak_is_caught():
    t0 = pd.Timestamp("2024-03-06 11:15", tz=ET)
    leaky = {
        "realised_vol": Feature(0.02, t0 - pd.Timedelta(days=1)),
        "next_day_return": Feature(0.05, t0 + pd.Timedelta(hours=1)),
    }
    with pytest.raises(ValueError, match="next_day_return"):
        assert_point_in_time(leaky, t0)


def test_the_message_names_every_offender_not_just_the_first():
    t0 = pd.Timestamp("2024-03-06 11:15", tz=ET)
    leaky = {
        "a": Feature(1.0, t0 + pd.Timedelta(hours=1)),
        "b": Feature(1.0, t0 + pd.Timedelta(days=3)),
        "clean": Feature(1.0, t0 - pd.Timedelta(days=1)),
    }
    with pytest.raises(ValueError) as exc:
        assert_point_in_time(leaky, t0)
    assert "a sourced" in str(exc.value) and "b sourced" in str(exc.value)
    assert "clean" not in str(exc.value)
