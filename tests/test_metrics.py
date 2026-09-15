import numpy as np
from scipy.stats import spearmanr

from event_latency.eval.metrics import cluster_bootstrap, within_fold_rank_corr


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
