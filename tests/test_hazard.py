import numpy as np
import pandas as pd
import pytest

from event_latency.models.hazard import (
    BUCKET_NAMES,
    bar_bucket, curves_from_params, expected_duration, fit_discrete_hazard, risk_score,
    survival_curves, to_person_period,
)

FEATURES = ["x"]


def _frame(durations, observed, x=None):
    n = len(durations)
    return pd.DataFrame({
        "duration_bars": np.asarray(durations, dtype=float),
        "observed": np.asarray(observed, dtype=bool),
        "x": np.zeros(n) if x is None else np.asarray(x, dtype=float),
    })


# --- person-period expansion ---------------------------------------------

def test_an_observed_event_gets_one_row_per_interval_and_resolves_on_the_last():
    pp = to_person_period(_frame([3], [True]), FEATURES)
    assert list(pp.t) == [0, 1, 2, 3]
    assert list(pp.y) == [0, 0, 0, 1]


def test_a_censored_event_contributes_rows_and_never_a_resolution():
    """It says 'still unresolved at each of these times' and then stops.
    Nothing is imputed and nothing is discarded."""
    pp = to_person_period(_frame([3], [False]), FEATURES)
    assert list(pp.t) == [0, 1, 2, 3]
    assert list(pp.y) == [0, 0, 0, 0]


def test_an_event_resolving_immediately_gets_a_single_row():
    pp = to_person_period(_frame([0], [True]), FEATURES)
    assert list(pp.t) == [0] and list(pp.y) == [1]


def test_row_count_is_the_sum_of_durations_plus_one_each():
    pp = to_person_period(_frame([0, 3, 35], [True, False, False]), FEATURES)
    assert len(pp) == 1 + 4 + 36


def test_features_are_carried_onto_every_row_of_their_event():
    pp = to_person_period(_frame([2, 1], [True, True], x=[7.0, 9.0]), FEATURES)
    assert list(pp.loc[pp.event_id == 0, "x"]) == [7.0, 7.0, 7.0]
    assert list(pp.loc[pp.event_id == 1, "x"]) == [9.0, 9.0]


def test_the_number_of_ones_equals_the_number_of_observed_events():
    frame = _frame([1, 5, 35, 2], [True, False, False, True])
    assert to_person_period(frame, FEATURES).y.sum() == 2


# --- baseline hazard buckets ---------------------------------------------

def test_bar_zero_is_its_own_bucket():
    assert bar_bucket(np.array([0, 1, 2, 3, 6, 7, 13, 14, 35])).tolist() == \
        [0, 1, 1, 2, 2, 3, 3, 4, 4]


# --- fitting --------------------------------------------------------------

def _synthetic(n=400, seed=0, hazard=0.05, effect=0.0, horizon=35):
    """Events whose per-interval hazard rises with x when `effect` > 0."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    h = 1 / (1 + np.exp(-(np.log(hazard / (1 - hazard)) + effect * x)))
    durations, observed = [], []
    for i in range(n):
        d, obs = horizon, False
        for t in range(horizon + 1):
            if rng.random() < h[i]:
                d, obs = t, True
                break
        durations.append(d)
        observed.append(obs)
    return _frame(durations, observed, x)


def test_a_flat_hazard_is_recovered_as_flat():
    frame = _synthetic(effect=0.0)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
    assert result.params["x"] == pytest.approx(0.0, abs=0.25)


def test_a_covariate_that_speeds_resolution_gets_a_positive_coefficient():
    frame = _synthetic(n=800, effect=1.0)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
    assert result.params["x"] > 0.5


def _frailty(n=800, seed=3, effect=1.0, spread=2.0, horizon=35):
    """Events whose hazard also depends on a term the model never sees."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    hidden = rng.normal(0, spread, n)              # never passed as a feature
    logit = np.log(0.05 / 0.95) + effect * x + hidden
    h = 1 / (1 + np.exp(-logit))
    durations, observed = [], []
    for i in range(n):
        d, obs = horizon, False
        for t in range(horizon + 1):
            if rng.random() < h[i]:
                d, obs = t, True
                break
        durations.append(d)
        observed.append(obs)
    return _frame(durations, observed, x)


def _naive_and_clustered(frame):
    import statsmodels.api as sm
    from event_latency.models.hazard import _design

    pp = to_person_period(frame, FEATURES)
    X, y = _design(pp, FEATURES, 35), pp["y"].to_numpy(dtype=float)
    return sm.Logit(y, X).fit(disp=False), fit_discrete_hazard(pp, FEATURES)


def test_naive_errors_are_fine_when_the_model_is_correctly_specified():
    """The likelihood factorises exactly, so person-period rows are conditionally
    independent. The row count is NOT pseudo-replication on its own."""
    naive, clustered = _naive_and_clustered(_synthetic(n=800, effect=1.0))
    assert clustered.bse["x"] / naive.bse["x"] == pytest.approx(1.0, abs=0.10)


def test_clustering_widens_the_errors_once_unmodelled_frailty_is_present():
    """Events differing in hazard for reasons the covariates miss correlate the
    residuals within an event, and then naive errors understate. A ~90% cure
    fraction makes that near-certain on the real data."""
    naive, clustered = _naive_and_clustered(_frailty())
    # Measured ~1.07 here. The effect is real but modest -- worth stating rather
    # than tuning the synthetic data until it looks dramatic.
    assert clustered.bse["x"] / naive.bse["x"] > 1.05


# --- prediction -----------------------------------------------------------

def test_survival_curves_start_below_one_and_never_increase():
    frame = _synthetic(n=200)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
    curves = survival_curves(result, frame, FEATURES, horizon=35)

    assert curves.shape == (200, 36)
    assert (curves <= 1.0).all() and (curves > 0.0).all()
    assert (np.diff(curves, axis=1) <= 1e-12).all()


def test_expected_duration_is_longer_when_the_hazard_is_lower():
    slow = _synthetic(n=400, hazard=0.01, seed=1)
    fast = _synthetic(n=400, hazard=0.20, seed=1)
    rms = []
    for frame in (slow, fast):
        result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
        rms.append(expected_duration(
            survival_curves(result, frame, FEATURES, horizon=35)).mean())
    assert rms[0] > rms[1]


def test_risk_score_is_the_negated_expected_duration():
    frame = _synthetic(n=100)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
    curves = survival_curves(result, frame, FEATURES, horizon=35)
    assert np.allclose(risk_score(curves), -expected_duration(curves))


def test_buckets_are_trimmed_to_those_the_horizon_can_reach():
    """An unreachable bucket is an all-zero column: rank-deficient design, and
    IRLS fails with a bare 'Singular matrix'. Every H below 14 broke on this."""
    from event_latency.models.hazard import bucket_names

    assert bucket_names(35) == list(BUCKET_NAMES)
    assert "bars_14plus" not in bucket_names(12)
    assert "bars_7_13" in bucket_names(12)
    assert len(bucket_names(1)) >= 2


def test_a_short_horizon_fits_without_a_singular_design():
    frame = _synthetic(n=400, effect=0.5, horizon=8)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES, horizon=8)
    assert np.isfinite(result.params).all()


def test_curves_rebuilt_from_saved_params_match_the_fitted_model():
    frame = _synthetic(n=300, effect=0.8)
    result = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)
    assert np.allclose(curves_from_params(frame, FEATURES, 35, result.params),
                       survival_curves(result, frame, FEATURES, 35))
