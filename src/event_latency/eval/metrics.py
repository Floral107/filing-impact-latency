"""Uncertainty and ranking statistics that respect how events actually depend."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from event_latency.models.baselines import decile, km_at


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


# --- survival metrics under censoring -----------------------------------------
#
# Why not the C-index alone: it only ranks. A model whose every probability is
# off by a constant factor keeps the same C, so C cannot say whether a predicted
# "30% chance" means 30%. It also folds detection and timing into one number --
# the Phase 4 hazard model scored 0.66 while its timing correlation was zero.
#
# Why not the error of a predicted duration: a censored event has no true
# duration to compare with. Scoring only the resolved ones keeps the fast events
# and drops the slow -- the naive-median bias again -- and with ~90% never
# resolving, a predicted duration is not even defined for most events.
#
# Each metric below weights by 1 / P(still being watched), so an event whose
# status at bar t is unknown is stood in for by comparable events that were
# watched. That is only valid if being cut off is unrelated to what the event
# would have done -- independent censoring. It is not quite true here: a later
# filing cuts off 32% of Item 7.01 events against 16% of earnings, and item type
# also predicts resolution. `strata` estimates P(still being watched) within
# each group instead, so events are stood in for by their own kind (Gerds &
# Schumacher 2006 use covariate-dependent censoring weights for the same reason).
# Censoring that depends on the outcome *within* a group cannot be fixed this way.


def _status_at(durations, observed, t: int):
    """(resolved by bar t, known unresolved through bar t) masks."""
    d = np.asarray(durations, dtype=int)
    o = np.asarray(observed, dtype=bool)
    return o & (d <= t), (d > t) | (~o & (d == t))


def censoring_survival(durations, observed) -> np.ndarray:
    """G(u) = P(still being watched at bar u), for u = 0..max duration.

    Kaplan-Meier on the censoring times. Being cut off at bar v is only visible
    for an event still unresolved through v, so those are the risk set. An event
    that resolved at v is left out: whether its window would have ended at v is
    unknowable. Counting it as having survived v -- the reverse-KM default --
    understates the chance of being cut off, and biased every Brier score low by
    up to 0.002 in simulation. Being cut off at the horizon itself never lowers G
    inside the horizon.
    """
    d = np.asarray(durations, dtype=int)
    o = np.asarray(observed, dtype=bool)
    bars = np.arange(d.max() + 1)
    censored = ((d[None, :] == bars[:, None]) & ~o[None, :]).sum(axis=1)
    at_risk = (d[None, :] > bars[:, None]).sum(axis=1) + censored
    beyond = np.cumprod(1.0 - censored / np.maximum(at_risk, 1))   # P(C > u)
    return np.concatenate([[1.0], beyond[:-1]])                    # P(C >= u)


def _watch_probability(d: np.ndarray, o: np.ndarray, strata, width: int) -> np.ndarray:
    """G for each event from its own stratum, as (n_events, width).

    Bars past a stratum's longest duration stay 1; no metric reads them, since an
    event is only weighted at bars it was watched through.
    """
    strata = np.zeros(len(d)) if strata is None else np.asarray(strata)
    g = np.ones((len(d), width))
    for s in np.unique(strata):
        m = strata == s
        gs = censoring_survival(d[m], o[m])
        g[np.ix_(m, np.arange(len(gs)))] = gs
    return g


def brier_scores(curves: np.ndarray, durations, observed, times, strata=None) -> np.ndarray:
    """IPCW Brier score at each bar in `times` (Graf et al. 1999).

    `curves[i, t]` is the predicted chance event i is still unresolved after bar t.
    Resolved by t scores S(t)^2, weighted by 1/G(its resolution bar); known
    unresolved through t scores (1 - S(t))^2, weighted by 1/G(t); censored before
    t scores nothing, its weight carried by the rest. With no censoring every
    weight is 1 and this is the plain Brier score.
    """
    d = np.asarray(durations, dtype=int)
    o = np.asarray(observed, dtype=bool)
    g = _watch_probability(d, o, strata, curves.shape[1])
    scores = []
    for t in times:
        resolved, unresolved = _status_at(d, o, t)
        s = curves[:, t]
        loss = np.zeros(len(d))
        loss[resolved] = s[resolved] ** 2 / g[resolved, d[resolved]]
        loss[unresolved] = (1.0 - s[unresolved]) ** 2 / g[unresolved, t]
        scores.append(float(loss.mean()))
    return np.array(scores)


def integrated_brier(curves: np.ndarray, durations, observed, strata=None) -> float:
    """Mean IPCW Brier score over every bar of the horizon."""
    return float(brier_scores(curves, durations, observed, range(curves.shape[1]), strata).mean())


def time_auc(risk, durations, observed, t: int, strata=None) -> float:
    """Cumulative/dynamic AUC at bar t (Uno et al. 2007).

    The chance an event resolved by t was ranked riskier than one known to be
    unresolved through t, cases weighted by 1/G(their resolution bar) and
    controls by 1/G(t) -- a constant that cancels unless G varies by stratum.
    Built from sorted ranks, so it is O(n log n) rather than all pairs.
    """
    d = np.asarray(durations, dtype=int)
    o = np.asarray(observed, dtype=bool)
    r = np.asarray(risk, dtype=float)
    cases, controls = _status_at(d, o, t)
    if not cases.any() or not controls.any():
        return float("nan")
    g = _watch_probability(d, o, strata, max(d.max(), t) + 1)
    w, v = 1.0 / g[cases, d[cases]], 1.0 / g[controls, t]
    order = np.argsort(r[controls])
    rn, cum = r[controls][order], np.concatenate([[0.0], np.cumsum(v[order])])
    lo = np.searchsorted(rn, r[cases], side="left")
    hi = np.searchsorted(rn, r[cases], side="right")
    return float((w * (cum[lo] + 0.5 * (cum[hi] - cum[lo]))).sum() / (w.sum() * cum[-1]))


def calibration_table(
    curves: np.ndarray, durations, observed, t: int, n_bins: int = 10
) -> pd.DataFrame:
    """Predicted against observed chance of resolving by bar t, in bins of prediction.

    Observed is 1 - Kaplan-Meier within each bin, so a censored event counts for
    the bars it was watched rather than being dropped or counted as unresolved.
    """
    d = np.asarray(durations, dtype=int)
    o = np.asarray(observed, dtype=bool)
    pred = 1.0 - curves[:, t]
    bins = decile(pd.Series(pred), n_bins).to_numpy()
    rows = []
    for b in np.unique(bins):
        m = bins == b
        rows.append({"bin": int(b), "n": int(m.sum()), "predicted": float(pred[m].mean()),
                     "observed": 1.0 - km_at(d[m], o[m], t)})
    return pd.DataFrame(rows)
