import numpy as np
import pandas as pd
import pytest

from event_latency.labels.noise import cumulative_band, variance_profile

N_SLOTS = 7


def _hourly(n_sessions, sd_by_slot, seed=0):
    rng = np.random.default_rng(seed)
    idx, vals = [], []
    for d in pd.bdate_range("2024-01-01", periods=n_sessions):
        for s in range(N_SLOTS):
            idx.append(d + pd.Timedelta(hours=9.5 + s))
            vals.append(rng.normal(0, sd_by_slot[s]))
    index = pd.DatetimeIndex(idx, tz="America/New_York")
    ar = pd.Series(vals, index=index)
    slots = index.to_series().groupby(index.normalize()).cumcount()
    return ar, slots


def test_profile_recovers_a_flat_variance_structure():
    ar, slots = _hourly(300, [0.01] * N_SLOTS)
    prof = variance_profile(ar, slots, N_SLOTS)
    assert np.allclose(np.sqrt(prof), 0.01, atol=0.002)


def test_profile_recovers_the_overnight_slot_being_far_more_volatile():
    """Slot 0 carries the overnight gap. The profile must see that."""
    sds = [0.03] + [0.01] * 6
    prof = variance_profile(*_hourly(300, sds), N_SLOTS)
    assert np.sqrt(prof[0]) / np.sqrt(prof[1:]).mean() == pytest.approx(3.0, abs=0.4)


def test_band_reduces_to_sqrt_n_when_slots_are_homoskedastic():
    prof = np.full(N_SLOTS, 0.01**2)
    band = cumulative_band(prof, [0, 1, 2, 3, 4, 5, 6])
    assert np.allclose(band, 0.01 * np.sqrt(np.arange(1, 8)))


def test_a_path_starting_at_the_overnight_bar_gets_a_wider_band():
    """Same number of bars, different starting slot -> different band. This is
    the whole reason sigma*sqrt(n) fails intraday."""
    prof = np.array([0.03**2] + [0.01**2] * 6)
    from_open = cumulative_band(prof, [0, 1, 2])
    from_midday = cumulative_band(prof, [3, 4, 5])
    # 3 bars from the open accumulate 9+1+1 units of variance against 1+1+1
    assert from_open[-1] / from_midday[-1] == pytest.approx(np.sqrt(11 / 3))


def test_band_uses_the_real_slot_sequence_not_a_modular_guess():
    """A session missing its 11:30 bar must still get the right band."""
    prof = np.arange(1, N_SLOTS + 1, dtype=float) ** 2
    assert cumulative_band(prof, [0, 1, 3])[-1] == pytest.approx(np.sqrt(1 + 4 + 16))


def test_a_thinly_traded_slot_raises_rather_than_being_imputed():
    ar, slots = _hourly(300, [0.01] * N_SLOTS)
    keep = slots.reindex(ar.index) != 4
    with pytest.raises(ValueError, match="does not trade every hour"):
        variance_profile(ar[keep], slots, N_SLOTS)


def test_a_missing_slot_in_the_profile_is_rejected():
    prof = np.array([0.01**2] * 6 + [np.nan])
    with pytest.raises(ValueError, match="non-positive or missing slot"):
        cumulative_band(prof, [5, 6])
