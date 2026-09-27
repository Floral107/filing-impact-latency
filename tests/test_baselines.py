import numpy as np
import pandas as pd
import pytest

from event_latency.models.baselines import (
    concordance, constant_baseline, decile, group_baseline, group_rates,
    group_km_curves, km_at, km_curve, km_median, km_on_grid,
)


def test_km_median_matches_the_plain_median_with_no_censoring():
    d = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert km_median(d, [True] * 10) == pytest.approx(5.0)


def test_the_naive_median_is_biased_low_and_km_is_not():
    """The point of the module. 10 fast events resolve; 90 slow ones are censored
    at the horizon. The naive median sees only the fast ones."""
    durations = [1.0] * 10 + [35.0] * 90
    observed = [True] * 10 + [False] * 90

    naive = float(np.median([d for d, o in zip(durations, observed) if o]))
    assert naive == 1.0                       # flatteringly small
    assert km_median(durations, observed) is None   # honestly undefined


def test_km_median_is_none_not_large_when_the_curve_never_reaches_half():
    assert km_median([5.0] * 20 + [35.0] * 80, [True] * 20 + [False] * 80) is None


def test_s_at_h_is_usable_when_the_median_is_not():
    """With 20% resolving, S(H) is 0.8 -- informative where the median is None."""
    d, o = [5.0] * 20 + [35.0] * 80, [True] * 20 + [False] * 80
    assert km_median(d, o) is None
    assert km_at(d, o, 35) == pytest.approx(0.8, abs=0.01)


def test_a_censored_observation_counts_as_at_risk_not_as_a_resolution():
    """Censoring at t=5 must not pull S down the way an event at t=5 would."""
    as_event = km_at([1.0, 5.0], [True, True], 10)
    as_censored = km_at([1.0, 5.0], [True, False], 10)
    assert as_censored > as_event
    assert as_censored == pytest.approx(0.5)


def test_km_curve_starts_at_one_and_never_increases():
    curve = km_curve([1, 2, 3, 4, 5], [True, True, False, True, True])
    assert curve.iloc[0] == pytest.approx(1.0)
    assert (curve.diff().dropna() <= 1e-12).all()


# --- concordance ----------------------------------------------------------

def test_the_constant_baseline_scores_exactly_half():
    """It ranks nothing, so it is the floor every model must clear."""
    frame = pd.DataFrame({"duration_bars": [1.0, 5, 10, 20], "observed": [True] * 4})
    c = concordance(frame.duration_bars, frame.observed, constant_baseline(frame))
    assert c == pytest.approx(0.5)


def test_a_perfect_risk_ordering_scores_one():
    durations = [1.0, 2, 3, 4, 5]
    risk = [5.0, 4, 3, 2, 1]              # highest risk resolves first
    assert concordance(durations, [True] * 5, risk) == pytest.approx(1.0)


def test_a_reversed_risk_ordering_scores_zero():
    assert concordance([1.0, 2, 3, 4, 5], [True] * 5, [1.0, 2, 3, 4, 5]) == pytest.approx(0.0)


# --- grouping -------------------------------------------------------------

def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "duration_bars": rng.integers(0, 36, n).astype(float),
        "observed": rng.random(n) < 0.2,
        "item": rng.choice(["2.02", "7.01", "rare"], n, p=[0.5, 0.45, 0.05]),
        "liquidity": rng.normal(15, 2, n),
    })


def test_small_groups_are_pooled_rather_than_fitted_on_a_handful():
    got = group_rates(_frame(), "item", horizon=35)
    assert "rare" not in set(got.item)
    assert "other" in set(got.item)


def test_group_baseline_falls_back_to_the_overall_rate_for_small_groups():
    frame = _frame()
    risk = group_baseline(frame, "item", horizon=35)
    overall = frame.observed.mean()
    assert np.allclose(risk[frame.item == "rare"], overall)


def test_group_baseline_covers_every_row():
    frame = _frame()
    assert np.isfinite(group_baseline(frame, "item", horizon=35)).all()


def test_decile_survives_ties_that_collapse_the_buckets():
    assert decile(pd.Series([1.0] * 50)).notna().all()


def test_decile_splits_a_spread_variable_into_buckets():
    got = decile(pd.Series(np.arange(100, dtype=float)))
    assert got.nunique() == 10


def test_the_observed_column_does_not_shadow_the_groupby_flag():
    """`frame.groupby(by).observed` returns GroupBy's own `observed` parameter,
    not a column of that name. Bracket access is load-bearing here."""
    frame = _frame()
    rates = frame.groupby("item", observed=True)["observed"].mean()
    assert isinstance(rates, pd.Series) and len(rates) == 3


def test_out_of_sample_rates_ignore_the_labels_they_are_scored_on():
    """Phase 4 concatenated train and test before computing group rates, so the
    test set's own labels leaked into the baseline it was scored with."""
    train, test = _frame(seed=1), _frame(seed=2)
    flipped = test.assign(observed=~test["observed"])

    clean = lambda t: group_baseline(train, "item", 35, apply_to=t)
    assert np.allclose(clean(test), clean(flipped))

    leaky = lambda t: group_baseline(pd.concat([train, t]), "item", 35)[len(train):]
    assert not np.allclose(leaky(test), leaky(flipped))


def test_km_on_grid_matches_km_at_at_every_bar():
    frame = _frame(seed=3)
    grid = km_on_grid(frame.duration_bars, frame.observed, 35)
    for t in (0, 1, 7, 20, 35):
        assert grid[t] == pytest.approx(km_at(frame.duration_bars, frame.observed, t))


def test_group_km_curves_give_small_groups_the_overall_curve():
    train = _frame(seed=4)
    curves = group_km_curves(train, "item", train, 35)
    rare = (train.item == "rare").to_numpy()
    assert np.allclose(curves[rare], km_on_grid(train.duration_bars, train.observed, 35))
    part = train[train.item == "2.02"]
    assert np.allclose(curves[(train.item == "2.02").to_numpy()],
                       km_on_grid(part.duration_bars, part.observed, 35))
