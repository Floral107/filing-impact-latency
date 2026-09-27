import numpy as np
import pandas as pd
import pytest

from event_latency.features.build import (
    MODEL_FEATURES, build, event_features, price_features, to_frame,
)
from event_latency.features.pit import Feature, assert_point_in_time

ET = "America/New_York"
T0 = pd.Timestamp("2024-03-08 11:15", tz=ET)          # a Friday, in session


def _bars(n=120, last="2024-03-07", drift=0.0, vol_tail=None):
    idx = pd.bdate_range(end=last, periods=n)
    close = 100.0 * np.cumprod(np.full(n, 1.0 + drift))
    volume = np.full(n, 1_000_000.0)
    if vol_tail is not None:
        volume[-5:] = vol_tail
    return pd.DataFrame({"close": close, "volume": volume}, index=idx)


# --- event features -------------------------------------------------------

def test_item_dummies_reflect_the_filing():
    f = event_features(T0, "2.02,9.01")
    assert f["item_2_02"].value == 1.0
    assert f["item_7_01"].value == 0.0
    assert f["n_items"].value == 2.0          # 9.01 counts toward complexity


def test_clock_features_come_straight_from_t0():
    f = event_features(T0, "2.02")
    assert f["hour_of_day"].value == pytest.approx(11.25)
    assert f["in_session"].value == 1.0
    assert f["is_friday"].value == 1.0        # DellaVigna-Pollet channel


def test_an_after_close_event_is_not_marked_in_session():
    f = event_features(pd.Timestamp("2024-03-06 16:22", tz=ET), "2.02")
    assert f["in_session"].value == 0.0


def test_a_premarket_event_is_not_marked_in_session():
    f = event_features(pd.Timestamp("2024-03-06 07:01", tz=ET), "2.02")
    assert f["in_session"].value == 0.0


def test_event_features_are_sourced_at_t0_exactly():
    """They come from the filing, which is known at t0 -- not before it."""
    f = event_features(T0, "2.02")
    assert all(x.source_ts == T0 for x in f.values())
    assert_point_in_time(f, T0)               # <= t0 is allowed for these


# --- price features -------------------------------------------------------

def test_runup_measures_the_move_before_the_event():
    f = price_features(_bars(drift=0.01), T0)
    assert f["runup_5d"].value == pytest.approx(1.01**5 - 1, rel=1e-6)
    assert f["runup_20d"].value == pytest.approx(1.01**20 - 1, rel=1e-6)


def test_abnormal_volume_is_recent_over_baseline():
    f = price_features(_bars(vol_tail=3_000_000.0), T0)
    assert f["abnormal_volume"].value > 2.0


def test_flat_volume_gives_an_abnormal_volume_of_one():
    assert price_features(_bars(), T0)["abnormal_volume"].value == pytest.approx(1.0)


def test_too_little_history_raises_rather_than_returning_a_fragile_number():
    with pytest.raises(ValueError, match="need >=60"):
        price_features(_bars(n=30), T0)


def test_price_features_never_source_later_than_t0():
    f = price_features(_bars(), T0)
    assert_point_in_time(f, T0)


def test_the_event_days_own_bar_cannot_reach_a_price_feature():
    """An in-session t0 must not see its own session, whose bar holds the
    reaction. With history ending on t0's date, the last usable bar is the day
    before -- and a huge move on t0's date must not move any feature."""
    bars = _bars(n=120, last="2024-03-08")
    spiked = bars.copy()
    spiked.loc[spiked.index[-1], "close"] *= 5.0

    assert (price_features(bars, T0)["runup_5d"].value
            == pytest.approx(price_features(spiked, T0)["runup_5d"].value))


def test_an_after_close_t0_may_use_that_days_bar():
    """The mirror case: at 16:22 the session is complete, so a move on that day
    is legitimate information and SHOULD change the feature."""
    t0 = pd.Timestamp("2024-03-08 16:22", tz=ET)
    bars = _bars(n=120, last="2024-03-08")
    spiked = bars.copy()
    spiked.loc[spiked.index[-1], "close"] *= 5.0

    assert (price_features(bars, t0)["runup_5d"].value
            != pytest.approx(price_features(spiked, t0)["runup_5d"].value))


# --- assembly -------------------------------------------------------------

def test_build_assembles_both_groups_and_passes_the_guard():
    f = build(T0, "2.02,9.01", _bars())
    assert {"item_2_02", "is_friday", "runup_5d", "realised_vol_20d"} <= set(f)
    assert len(f) == 15          # 10 event + 5 price; bump deliberately, not by accident


def test_build_rejects_a_leaked_feature_smuggled_in():
    """The assertion is what stands between a leak and a good-looking result."""
    f = build(T0, "2.02", _bars())
    f["tomorrow_return"] = Feature(0.05, T0 + pd.Timedelta(1, "D"))
    with pytest.raises(ValueError, match="tomorrow_return"):
        assert_point_in_time(f, T0)


def test_to_frame_drops_source_timestamps_and_keeps_values():
    frame = to_frame([build(T0, "2.02", _bars()), build(T0, "7.01", _bars())])
    assert list(frame.item_2_02) == [1.0, 0.0]
    assert frame.shape == (2, 15)
    assert frame.dtypes.map(lambda d: d.kind).eq("f").all()


def test_an_untraded_name_is_rejected_not_returned_as_nan():
    """Zero volume means no latency to measure. A silent NaN would be imputed
    or dropped downstream without ever being counted as a rejection."""
    dead = _bars()
    dead["volume"] = 0.0
    with pytest.raises(ValueError, match="not tradeable"):
        price_features(dead, T0)


def test_features_are_finite_for_a_tradeable_name():
    f = price_features(_bars(), T0)
    assert all(np.isfinite(x.value) for x in f.values())


def test_the_model_sees_exactly_what_build_produced_minus_in_session():
    """A feature the model sees must have come through `build`, and vice versa."""
    assert set(build(T0, "2.02,9.01", _bars())) == set(MODEL_FEATURES) | {"in_session"}
