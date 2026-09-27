import numpy as np
import pytest
from scipy.stats import mannwhitneyu, spearmanr

from event_latency.eval.metrics import (
    brier_scores, calibration_table, censoring_survival, cluster_bootstrap, time_auc,
    within_fold_rank_corr,
)


def test_resamples_are_made_of_whole_groups():
    groups = np.array([0, 0, 0, 1, 2, 2])
    sizes = np.bincount(groups)
    whole = []

    def stat(idx):
        counts = np.bincount(groups[idx], minlength=len(sizes))
        whole.append(bool(np.all(counts % sizes == 0)))
        return 0.0

    cluster_bootstrap(stat, groups, 300, np.random.default_rng(0))
    assert all(whole)


def test_resampling_days_widens_the_interval_when_days_share_a_shock():
    """50 days x 10 events, nearly all variation at the day level. Treating the
    500 events as independent claims ~sqrt(10)x more precision than exists."""
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(50), 10)
    values = rng.normal(0, 1, 50)[days] + rng.normal(0, 0.05, 500)
    mean = lambda idx: values[idx].mean()

    iid = cluster_bootstrap(mean, np.arange(500), 2000, np.random.default_rng(2))
    by_day = cluster_bootstrap(mean, days, 2000, np.random.default_rng(3))
    assert by_day.std() > 2.5 * iid.std()


def test_independent_events_give_similar_intervals_either_way():
    rng = np.random.default_rng(4)
    days = np.repeat(np.arange(50), 10)
    values = rng.normal(0, 1, 500)
    mean = lambda idx: values[idx].mean()

    iid = cluster_bootstrap(mean, np.arange(500), 2000, np.random.default_rng(5))
    by_day = cluster_bootstrap(mean, days, 2000, np.random.default_rng(6))
    assert 0.7 < by_day.std() / iid.std() < 1.4


def test_group_labels_can_be_dates():
    dates = np.array(["2024-01-02", "2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    out = cluster_bootstrap(lambda idx: float(len(idx)), dates, 10, np.random.default_rng(0))
    assert np.isfinite(out).all()


def test_a_between_fold_level_shift_is_not_mistaken_for_ordering_skill():
    """Within each fold prediction and outcome are independent. A later fold
    predicting higher AND resolving later makes raw pooled Spearman look strong."""
    rng = np.random.default_rng(7)
    pred = np.concatenate([rng.uniform(0, 1, 200), rng.uniform(10, 11, 200)])
    actual = np.concatenate([rng.uniform(0, 10, 200), rng.uniform(20, 30, 200)])
    fold = np.repeat([0, 1], 200)

    assert spearmanr(pred, actual).statistic > 0.5
    assert abs(within_fold_rank_corr(pred, actual, fold)) < 0.15


def test_perfect_ordering_inside_each_fold_scores_one():
    pred = np.array([1.0, 2, 3, 10, 20, 30])
    actual = np.array([5.0, 6, 7, 1, 2, 3])
    fold = np.array([0, 0, 0, 1, 1, 1])
    assert within_fold_rank_corr(pred, actual, fold) == np.float64(1.0)


# --- survival metrics under censoring -----------------------------------------

def _sim_survival(n, seed, horizon=35):
    """Known per-event hazards, true resolution bars, independent censoring."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.01, 0.15, n)
    t_true = rng.geometric(h) - 1                        # resolution bar 0, 1, 2, ...
    watched = rng.integers(0, 3 * (horizon + 1), n)      # last bar watched
    d = np.minimum(np.minimum(t_true, watched), horizon)
    o = (t_true <= watched) & (t_true <= horizon)
    curves = (1 - h)[:, None] ** (np.arange(horizon + 1)[None, :] + 1)
    return curves, t_true, d, o


# Worked by hand. B is cut off at bar 1, so from bar 2 on only 3 of the 4 events
# still at risk are watched: G = 1, 1, 3/4, 3/4, ...  At t = 5, A and C are cases,
# D and E controls, B unknown -- it scores nothing but stays in the Brier mean.
#                A     B      C     D      E
_HAND_D = np.array([0, 1, 3, 35, 35])
_HAND_O = np.array([True, False, True, False, False])
_HAND_RISK = np.array([0.9, 0.5, 0.2, 0.4, 0.1])


def test_time_auc_weights_each_case_by_its_own_censoring_probability():
    # A beats both controls (weight 1); C beats only E (weight 4/3).
    # Unweighted this would be 3/4.
    assert time_auc(_HAND_RISK, _HAND_D, _HAND_O, 5) == pytest.approx((2 + 4 / 3) / ((1 + 4 / 3) * 2))


def test_brier_weights_match_the_hand_computation():
    s5 = np.array([0.1, 0.5, 0.8, 0.6, 0.9])
    curves = np.tile(s5[:, None], (1, 36))
    expected = (0.1**2 + 0.8**2 * 4 / 3 + 0.4**2 * 4 / 3 + 0.1**2 * 4 / 3) / 5
    assert brier_scores(curves, _HAND_D, _HAND_O, [5])[0] == pytest.approx(expected)


def test_an_event_resolving_in_a_bar_is_not_at_risk_of_being_cut_off_in_it():
    # At bar 2 one event resolves and one is cut off. Only the cut-off one and the
    # two still running were unresolved through bar 2, so G falls by 1/3, not 1/4.
    g = censoring_survival(np.array([2, 2, 5, 35]), np.array([True, False, True, False]))
    assert g[3] == pytest.approx(2 / 3)


def test_censoring_at_the_horizon_does_not_lower_g_inside_it():
    d = np.array([0, 3, 5, 35, 35])
    o = np.array([True, True, True, False, False])
    assert np.allclose(censoring_survival(d, o), 1.0)


def test_ipcw_brier_is_the_plain_brier_score_without_censoring():
    curves, t_true, _, _ = _sim_survival(2000, 2)
    d, o = np.minimum(t_true, 35), t_true <= 35
    for t in (0, 10, 35):
        plain = np.mean((curves[:, t] - (t_true > t)) ** 2)
        assert brier_scores(curves, d, o, [t])[0] == pytest.approx(plain)


def test_ipcw_brier_recovers_the_uncensored_score_under_independent_censoring():
    """The point of the weights: censored data give the score the full data would.

    Dropping the weights misses by 0.008 at bar 20 and 0.015 at bar 35 here;
    the weighted score is within 0.002.
    """
    curves, t_true, d, o = _sim_survival(40000, 1)
    for t in (0, 5, 20, 35):
        truth = np.mean((curves[:, t] - (t_true > t)) ** 2)
        assert brier_scores(curves, d, o, [t])[0] == pytest.approx(truth, abs=0.005)


def test_time_auc_is_one_for_a_perfect_ranking_and_zero_for_a_reversed_one():
    d = np.array([0, 1, 2, 10, 20, 30])
    o = np.ones(6, dtype=bool)
    assert time_auc(-d.astype(float), d, o, 5) == 1.0
    assert time_auc(d.astype(float), d, o, 5) == 0.0


def test_time_auc_counts_ties_as_half():
    assert time_auc(np.array([1.0, 1.0]), np.array([0, 10]), np.array([True, True]), 5) == 0.5


def test_time_auc_recovers_the_uncensored_value_under_independent_censoring():
    curves, t_true, d, o = _sim_survival(40000, 3)
    t = 10
    risk = 1 - curves[:, t]
    cases, controls = risk[t_true <= t], risk[t_true > t]
    truth = mannwhitneyu(cases, controls).statistic / (len(cases) * len(controls))
    assert time_auc(risk, d, o, t) == pytest.approx(truth, abs=0.01)


def test_strata_recover_the_truth_when_censoring_depends_on_the_group():
    """Group 1 resolves faster AND is cut off sooner, as 7.01s are against earnings.

    One pooled G mixes the groups' censoring and misses by ~0.007; G within each
    group recovers the uncensored scores. Group 1 is still watched past bar 20 --
    a group never watched through t cannot be recovered by any weighting.
    """
    rng = np.random.default_rng(0)
    n = 40000
    group = rng.random(n) < 0.5
    h = np.where(group, rng.uniform(0.02, 0.2, n), rng.uniform(0.002, 0.02, n))
    t_true = rng.geometric(h) - 1
    watched = np.where(group, rng.integers(0, 50, n), rng.integers(0, 400, n))
    d = np.minimum(np.minimum(t_true, watched), 35)
    o = (t_true <= watched) & (t_true <= 35)
    curves = (1 - h)[:, None] ** (np.arange(36)[None, :] + 1)
    for t in (10, 20):
        risk = 1 - curves[:, t]
        auc = mannwhitneyu(risk[t_true <= t], risk[t_true > t]).statistic / (
            (t_true <= t).sum() * (t_true > t).sum())
        brier = np.mean((curves[:, t] - (t_true > t)) ** 2)
        assert time_auc(risk, d, o, t, group) == pytest.approx(auc, abs=0.003)
        assert brier_scores(curves, d, o, [t], group)[0] == pytest.approx(brier, abs=0.003)


def test_calibration_holds_for_a_correctly_specified_model():
    curves, _, d, o = _sim_survival(40000, 4)
    table = calibration_table(curves, d, o, 10, n_bins=5)
    assert np.allclose(table["observed"], table["predicted"], atol=0.02)


def test_calibration_of_a_constant_prediction_is_one_bin():
    curves, _, d, o = _sim_survival(500, 6)
    table = calibration_table(np.tile(curves.mean(axis=0), (500, 1)), d, o, 10)
    assert len(table) == 1 and table["n"].iloc[0] == 500
