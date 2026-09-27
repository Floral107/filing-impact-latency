"""Naive baselines. Everything later has to beat these, or be reported as not beating them.

**The median of observed durations is the wrong number, and it is biased in the
flattering direction.** With ~90% censoring it is computed only over events that
resolved -- which are exactly the fast ones. Slow events are still censored at H
and never enter it. So a naive median looks reassuringly small while saying
nothing about the population.

Kaplan-Meier is the estimator that uses censored observations instead of
discarding them. At each time with an event it multiplies in the conditional
survival `1 - d/n`, where `n` is everyone still at risk. A censored observation
contributes to `n` up to the moment it drops out -- it is counted as "had not
resolved yet", which is exactly what it tells us, and then removed from the
denominator rather than being treated as a resolution.

With censoring this heavy the curve may never reach 0.5, in which case the median
is **undefined**, not large. `km_median` returns None and says so rather than
extrapolating. That is not a gap in the analysis; it is the censoring telling you
what the data cannot support.

The constant baseline scores a C-index of exactly 0.5 by construction -- it ranks
nothing. It is the floor, and a model that fails to clear it is worthless no
matter how good its calibration looks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index

MIN_GROUP = 30


def km_curve(durations, observed) -> pd.Series:
    """Kaplan-Meier survival function S(t)."""
    fitter = KaplanMeierFitter()
    fitter.fit(np.asarray(durations, dtype=float), np.asarray(observed, dtype=bool))
    return fitter.survival_function_.iloc[:, 0]


def km_median(durations, observed) -> float | None:
    """Median survival, or None when the curve never falls to 0.5.

    None means undefined, not large: more than half the population had not
    resolved by the end of the horizon.
    """
    median = KaplanMeierFitter().fit(
        np.asarray(durations, dtype=float), np.asarray(observed, dtype=bool)
    ).median_survival_time_
    return None if not np.isfinite(median) else float(median)


def km_at(durations, observed, t: float) -> float:
    """S(t) -- the share still unresolved at t. Usable when the median is not."""
    curve = km_curve(durations, observed)
    upto = curve[curve.index <= t]
    return float(upto.iloc[-1]) if len(upto) else 1.0


def group_rates(frame: pd.DataFrame, by: str, horizon: int) -> pd.DataFrame:
    """Per-group KM summary. Groups below MIN_GROUP are pooled into 'other'."""
    counts = frame[by].value_counts()
    small = counts[counts < MIN_GROUP].index
    key = frame[by].where(~frame[by].isin(small), "other")

    out = []
    for name, part in frame.groupby(key, observed=True):
        out.append({
            by: name,
            "n": len(part),
            "observed": int(part["observed"].sum()),
            "exit_rate": float(part["observed"].mean()),
            "km_median": km_median(part["duration_bars"], part["observed"]),
            "s_at_h": km_at(part["duration_bars"], part["observed"], horizon),
        })
    return pd.DataFrame(out).sort_values("n", ascending=False, ignore_index=True)


def decile(series: pd.Series, q: int = 10) -> pd.Series:
    """Quantile bucket labels, robust to ties collapsing the bucket count."""
    flat = pd.Series(0, index=series.index, dtype="Int64")
    try:
        buckets = pd.qcut(series, q, labels=False, duplicates="drop")
    except ValueError:
        return flat
    # qcut with duplicates="drop" does NOT raise on constant input -- it returns
    # all-NaN, so the except above never fires for the case it was written for.
    return flat if buckets.isna().all() else buckets.astype("Int64")


def concordance(durations, observed, risk_scores) -> float:
    """Harrell's C-index. Higher risk should mean earlier resolution.

    `lifelines.concordance_index` expects a *predicted survival time*, so a risk
    score is negated before it goes in.
    """
    return float(concordance_index(
        np.asarray(durations, dtype=float),
        -np.asarray(risk_scores, dtype=float),
        np.asarray(observed, dtype=bool),
    ))


def constant_baseline(frame: pd.DataFrame) -> np.ndarray:
    """Predicts the same risk for everyone. C-index 0.5 by construction."""
    return np.zeros(len(frame))


def group_baseline(
    frame: pd.DataFrame, by: str, horizon: int, apply_to: pd.DataFrame | None = None
) -> np.ndarray:
    """Risk = the group's exit rate, estimated on `frame` and scored on `apply_to`.

    `apply_to` defaults to `frame` itself, which is in-sample. Out of sample it
    must be the test rows and `frame` must be training rows *only*: Phase 4
    passed train and test concatenated, so each group's rate absorbed the test
    set's own labels and the baseline was scored with the answers partly in hand.
    Groups seen fewer than MIN_GROUP times fall back to the overall rate rather
    than to a value fitted on a handful of events.
    """
    target = frame if apply_to is None else apply_to
    counts = frame[by].value_counts()
    # Bracket access, not attribute: the label column is called "observed", which
    # shadows GroupBy.observed -- `.observed` returns the groupby's own flag.
    rates = frame.groupby(by, observed=True)["observed"].mean()
    overall = float(frame["observed"].mean())
    usable = rates.where(counts >= MIN_GROUP, overall)
    return target[by].map(usable).fillna(overall).to_numpy(dtype=float)


def km_on_grid(durations, observed, horizon: int) -> np.ndarray:
    """Kaplan-Meier S(t) at every bar t = 0..horizon: the no-covariate prediction."""
    curve = km_curve(durations, observed)
    idx = np.searchsorted(curve.index.to_numpy(), np.arange(horizon + 1), side="right") - 1
    return np.where(idx >= 0, curve.to_numpy()[np.maximum(idx, 0)], 1.0)


def group_km_curves(
    train: pd.DataFrame, by: str, apply_to: pd.DataFrame, horizon: int
) -> np.ndarray:
    """Per-group Kaplan-Meier curves estimated on `train`, one row per `apply_to` event.

    The item baseline as a full survival curve rather than a single rate, so it can
    be scored with the same Brier and calibration machinery as the models. Groups
    seen fewer than MIN_GROUP times in training get the overall curve.
    """
    overall = km_on_grid(train["duration_bars"], train["observed"], horizon)
    curves = {
        name: km_on_grid(part["duration_bars"], part["observed"], horizon)
        for name, part in train.groupby(by)
        if len(part) >= MIN_GROUP
    }
    return np.vstack([curves.get(g, overall) for g in apply_to[by]])
