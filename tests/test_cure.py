import numpy as np
import pandas as pd
import pytest

from event_latency.models.cure import curves_from_params, fit_mixture_cure

H = 12        # tests check behaviour, not precision; H=35 costs 3x the rows


def _simulate(n, cure_effect, timing_effect, base_pi=0.3, base_h=0.15, seed=0):
    """Events where `x` may drive susceptibility, timing, both, or neither.

    Separating those channels is the whole purpose of the model, so the
    generator keeps them independent.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    pi = 1 / (1 + np.exp(-(np.log(base_pi / (1 - base_pi)) + cure_effect * x)))
    h = 1 / (1 + np.exp(-(np.log(base_h / (1 - base_h)) + timing_effect * x)))

    durations, observed = [], []
    for i in range(n):
        d, obs = H, False
        if rng.random() < pi[i]:                       # susceptible
            for t in range(H + 1):
                if rng.random() < h[i]:
                    d, obs = t, True
                    break
        durations.append(d)
        observed.append(obs)
    return pd.DataFrame({"duration_bars": np.array(durations, dtype=float),
                         "observed": np.array(observed, dtype=bool), "x": x})


FEATURES = ["x"]
# Most tests do not exercise multi-start, and three starts triples their cost.
FAST = (0.01,)


def test_em_increases_the_log_likelihood_monotonically():
    """If it ever decreases, the E or M step is wrong."""
    fit = fit_mixture_cure(_simulate(500, 0.0, 0.0), FEATURES, H, inits=FAST)
    path = np.array(fit.loglik)
    assert len(path) > 1
    assert (np.diff(path) > -1e-6).all()


def test_it_converges_on_well_behaved_data():
    fit = fit_mixture_cure(_simulate(500, 0.0, 0.0), FEATURES, H, inits=FAST)
    assert fit.converged and fit.n_iter < 300      # converged, not out of iterations


def test_the_cure_fraction_is_recovered():
    """30% susceptible by construction, so ~70% cured."""
    frame = _simulate(1200, 0.0, 0.0, base_pi=0.3)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    assert fit.susceptible_prob(frame).mean() == pytest.approx(0.30, abs=0.10)


def test_a_covariate_acting_only_on_susceptibility_lands_in_the_cure_part():
    """The point of the model: x drives WHETHER, not WHEN."""
    frame = _simulate(1200, cure_effect=1.5, timing_effect=0.0, seed=1)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    assert fit.cure.params["x"] > 0.6
    assert abs(fit.timing.params["x"]) < 0.4


def test_a_covariate_acting_only_on_timing_lands_in_the_timing_part():
    """The mirror: x drives WHEN, not WHETHER."""
    frame = _simulate(1200, cure_effect=0.0, timing_effect=1.5, seed=2)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    assert fit.timing.params["x"] > 0.6
    assert abs(fit.cure.params["x"]) < 0.5


def test_no_cure_fraction_reduces_to_an_ordinary_hazard_model():
    """With everyone susceptible, pi should go to ~1 and the timing part should
    match a plain discrete-time hazard fit."""
    from event_latency.models.hazard import fit_discrete_hazard, to_person_period

    frame = _simulate(900, 0.0, 0.0, base_pi=0.999, base_h=0.10, seed=3)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    plain = fit_discrete_hazard(to_person_period(frame, FEATURES), FEATURES)

    assert fit.susceptible_prob(frame).mean() > 0.9
    assert fit.timing.params["bar_0"] == pytest.approx(plain.params["bar_0"], abs=0.35)


def test_overall_survival_plateaus_above_zero_when_a_cure_fraction_exists():
    """The signature of a cure fraction: S(H) stops well above 0."""
    frame = _simulate(900, 0.0, 0.0, base_pi=0.25, base_h=0.4, seed=4)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    overall = fit.survival_curves(frame)
    assert overall[:, -1].mean() > 0.6


def test_the_conditional_curve_falls_far_below_the_overall_one():
    """Among susceptibles the impact does arrive; the plateau is the cured mass."""
    frame = _simulate(900, 0.0, 0.0, base_pi=0.25, base_h=0.4, seed=5)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    assert fit.conditional_curves(frame)[:, -1].mean() < 0.1
    assert fit.survival_curves(frame)[:, -1].mean() > 0.6


def test_curves_are_monotone_and_bounded():
    frame = _simulate(300, 0.5, 0.5, seed=6)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    for curves in (fit.survival_curves(frame), fit.conditional_curves(frame)):
        assert curves.shape == (300, H + 1)
        assert (curves <= 1.0 + 1e-9).all() and (curves >= 0.0).all()
        assert (np.diff(curves, axis=1) <= 1e-9).all()


def test_multistart_beats_the_neutral_start_that_lands_in_the_wrong_basin():
    """A w=0.5 start converges to a worse optimum on data with a real cure
    fraction. Multi-start must not return that solution."""
    from event_latency.models.cure import _em

    frame = _simulate(900, 0.0, 0.0, base_pi=0.25, base_h=0.4, seed=5)
    neutral = _em(frame, FEATURES, H, 0.5, max_iter=300, tol=1e-7)
    best = fit_mixture_cure(frame, FEATURES, H)      # all starts: that is the point

    assert best.loglik[-1] >= neutral.loglik[-1]
    assert best.susceptible_prob(frame).mean() < 0.40      # truth 0.25


def test_early_censoring_is_scored_at_its_own_bar_not_at_the_horizon():
    """A window ended at bar 1 by a competing filing was watched for two bars,
    not thirteen. Scoring it as surviving the whole horizon is strong false
    evidence that it never resolves, and drags the susceptible fraction down."""
    frame = _simulate(2000, 0.0, 0.0, base_pi=0.5, base_h=0.2, seed=11)
    cut = np.random.default_rng(12).random(len(frame)) < 0.6
    early = cut & (frame["duration_bars"] > 1).to_numpy()
    frame.loc[early, "duration_bars"] = 1.0
    frame.loc[early, "observed"] = False
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    assert fit.susceptible_prob(frame).mean() == pytest.approx(0.5, abs=0.08)


def test_curves_rebuilt_from_saved_params_match_the_fitted_model():
    """Pickles are off-limits, so coefficients are what gets saved."""
    frame = _simulate(600, 0.8, 0.5, seed=21)
    fit = fit_mixture_cure(frame, FEATURES, H, inits=FAST)
    rebuilt = curves_from_params(frame, FEATURES, H, fit.cure.params, fit.timing.params)
    assert np.allclose(rebuilt, fit.survival_curves(frame))
