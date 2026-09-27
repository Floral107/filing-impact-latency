"""Discrete-time hazard: survival analysis as ordinary logistic regression.

This is the entry point that needs no new machinery. Expand each event into one
row per interval it survived, with a binary target "did it resolve in *this*
interval, given it had not yet", and fit a logit. The fitted probability is the
discrete hazard h(t | x).

**What happens to a censored observation, concretely.** An event censored at H
contributes rows for t = 0..H, every one of them labelled y=0. It is never given
a y=1 row, because it never resolved. So it says exactly what it knows -- "still
unresolved at each of these times" -- and then stops contributing. Nothing is
imputed and nothing is discarded. Written out, one event's likelihood is

    observed at d:   [prod over t<d of (1 - h_t)] * h_d
    censored at H:    prod over t<=H of (1 - h_t)

and the logit's Bernoulli likelihood over the expanded rows is exactly that
product. That equivalence is the whole trick: the censored term is the survival
function, and it falls out of ordinary logistic regression for free.

**Two things that will bite if ignored.**

*Frailty, not pseudo-replication.* 3,396 events expand to ~112,000 rows from only
319 resolutions, which looks like pseudo-replication -- but it is not, under a
correctly specified model. The likelihood factorises exactly (see above), so the
rows are conditionally independent given survival and naive standard errors are
correct. Verified: on well-specified synthetic data, clustered and naive errors
agree to within a few percent.

What does break them is *unobserved event-level heterogeneity*. If events differ
in hazard for reasons the covariates do not capture, residuals correlate within an
event and naive errors understate. With a ~90% cure fraction that heterogeneity is
near-certain here, so errors are clustered by event as insurance -- and the test
suite pins that clustering widens them once frailty is actually present. The
effect is real but modest: ~7% wider on synthetic data with strong hidden
heterogeneity, against ~0% when the model is correct.

*The baseline hazard is not flat.* Bar 0 carries the opening gap for most events
and behaves nothing like bar 20. It is modelled with buckets matching the
deconvolution bins rather than a single slope -- five parameters, and they are
directly comparable to the recovered signal distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

BUCKET_EDGES = (0, 2, 6, 13)
BUCKET_NAMES = ("bar_0", "bars_1_2", "bars_3_6", "bars_7_13", "bars_14plus")


def bucket_names(horizon: int) -> list[str]:
    """The bucket columns reachable within `horizon`.

    Load-bearing. A bucket whose interval the horizon never reaches contributes
    an all-zero column, which makes the design rank-deficient and IRLS fail with
    a bare "Singular matrix". At H=12 `bars_14plus` can never be populated, so
    every horizon below 14 broke until this trimmed it.
    """
    # Bucket k covers t from BUCKET_EDGES[k-1]+1 upward, so it is reachable
    # only once the horizon gets there.
    reachable = 1 + sum(1 for edge in BUCKET_EDGES if horizon >= edge + 1)
    return list(BUCKET_NAMES[: max(2, min(reachable, len(BUCKET_NAMES)))])


def bar_bucket(t: np.ndarray) -> np.ndarray:
    """Bucket index for each interval, matching the deconvolution bins."""
    t = np.asarray(t)
    return np.select(
        [t == 0, t <= BUCKET_EDGES[1], t <= BUCKET_EDGES[2], t <= BUCKET_EDGES[3]],
        [0, 1, 2, 3],
        default=4,
    )


def to_person_period(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per interval each event survived.

    An event with duration d contributes rows t = 0..d. `y` is 1 only on the
    final row and only if the event was observed -- a censored event gets rows
    and no resolution, which is precisely what it tells us.
    """
    durations = frame["duration_bars"].to_numpy(dtype=int)
    counts = durations + 1
    event_id = np.repeat(np.arange(len(frame)), counts)
    t = np.concatenate([np.arange(c) for c in counts]) if len(frame) else np.array([])

    y = np.zeros(len(t), dtype=int)
    final_row = np.cumsum(counts) - 1
    y[final_row] = frame["observed"].to_numpy(dtype=int)

    out = pd.DataFrame({"event_id": event_id, "t": t, "y": y})
    for name in features:
        out[name] = frame[name].to_numpy()[event_id]
    return out


def _design(pp: pd.DataFrame, features: list[str], horizon: int) -> pd.DataFrame:
    names = bucket_names(horizon)
    codes = np.minimum(bar_bucket(pp["t"].to_numpy()), len(names) - 1)
    buckets = pd.get_dummies(
        pd.Categorical(codes, categories=range(len(names))), prefix="hz"
    ).astype(float)
    buckets.columns = names
    buckets.index = pp.index
    # No intercept: the five bucket dummies span it, and keeping both would make
    # the design rank-deficient.
    return pd.concat([buckets, pp[features].astype(float)], axis=1)


def fit_discrete_hazard(pp: pd.DataFrame, features: list[str], horizon: int | None = None):
    """Logit of resolution-in-this-interval, with errors clustered by event."""
    horizon = int(pp["t"].max()) if horizon is None else horizon
    X = _design(pp, features, horizon)
    return sm.Logit(pp["y"].to_numpy(dtype=float), X).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": pp["event_id"].to_numpy()}
    )


def hazard_grid_design(frame: pd.DataFrame, features: list[str], horizon: int):
    """The design matrix for predicting h(t|x) at every (event, interval).

    Built separately from `hazard_grid` because it does not depend on the fitted
    model: an iterative fitter can build it once instead of rebuilding an
    identical DataFrame and dummy expansion on every pass.
    """
    grid = pd.DataFrame({
        "event_id": np.repeat(np.arange(len(frame)), horizon + 1),
        "t": np.tile(np.arange(horizon + 1), len(frame)),
    })
    for name in features:
        grid[name] = frame[name].to_numpy()[grid["event_id"].to_numpy()]
    return _design(grid, features, horizon)


def hazard_grid(result, frame: pd.DataFrame, features: list[str], horizon: int):
    """h(t | x) for every event at every interval, as (n_events, horizon+1)."""
    design = hazard_grid_design(frame, features, horizon)
    return np.asarray(result.predict(design)).reshape(len(frame), horizon + 1)


def survival_curves(result, frame: pd.DataFrame, features: list[str], horizon: int):
    """S(t | x) for every event, as an (n_events, horizon+1) array.

    S(t) = prod over s<=t of (1 - h_s), which is the censored likelihood term
    evaluated forward rather than fitted.
    """
    return np.cumprod(1.0 - hazard_grid(result, frame, features, horizon), axis=1)


def expected_duration(curves: np.ndarray) -> np.ndarray:
    """Restricted mean survival time: sum of S(t) over the horizon.

    Used instead of a predicted median because with ~90% censoring most
    per-event curves never cross 0.5, so their median is undefined.
    """
    return curves.sum(axis=1)


def risk_score(curves: np.ndarray) -> np.ndarray:
    """Higher = resolves sooner. The negated restricted mean."""
    return -expected_duration(curves)


def curves_from_params(
    frame: pd.DataFrame, features: list[str], horizon: int, params: pd.Series
) -> np.ndarray:
    """S(t|x) rebuilt from saved coefficients, without the fitted object.

    Walk-forward fits are expensive and pickles are off-limits, so coefficients
    are persisted instead; this reproduces `survival_curves` from them.
    """
    X = hazard_grid_design(frame, features, horizon)[list(params.index)].to_numpy()
    h = 1.0 / (1.0 + np.exp(-(X @ params.to_numpy())))
    return np.cumprod(1.0 - h.reshape(len(frame), horizon + 1), axis=1)
