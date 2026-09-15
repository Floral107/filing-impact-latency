"""Uncertainty and ranking statistics that respect how events actually depend."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def cluster_bootstrap(
    statistic: Callable[[np.ndarray], float],
    groups,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sampling distribution of `statistic(idx)` when whole groups are resampled.

    Events filed on the same trading day share that day's market move, so they
    are not independent draws. Resampling events one at a time counts ~9.5
    correlated events as ~9.5 separate pieces of evidence and makes intervals
    too narrow. Resampling days keeps each day's events together.

    Pass `groups=np.arange(n)` to get the ordinary event-level bootstrap.
    """
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    n_groups = len(members)

    out = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, n_groups, n_groups)
        out[b] = statistic(np.concatenate([members[g] for g in picked]))
    return out


def within_fold_rank_corr(pred, actual, fold) -> float:
    """Spearman correlation on ranks taken inside each fold, then pooled.

    Each walk-forward fold has its own fitted model. Pooling raw predictions
    would let a between-fold shift -- a later model predicting uniformly longer
    survival in a period that happened to resolve more slowly -- register as
    ordering skill it does not have. Ranking within the fold removes the level
    and keeps only the ordering.
    """
    frame = pd.DataFrame({"pred": pred, "actual": actual, "fold": fold})
    ranks = frame.groupby("fold")[["pred", "actual"]].rank(pct=True)
    return float(np.corrcoef(ranks["pred"], ranks["actual"])[0, 1])
