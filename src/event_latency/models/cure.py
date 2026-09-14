"""Mixture-cure survival: separate "will it ever resolve" from "when".

The plain hazard model reported an out-of-sample C-index of 0.66, but the rank
correlation between its risk score and actual duration among events that *did*
resolve was +0.005. All of the apparent skill was detection. A combined metric
cannot show that; this model makes the split structural.

Each event is either **susceptible** -- its impact will eventually clear the band
-- with probability pi(x), or **cured**, meaning it never will. Given susceptible,
resolution follows a discrete hazard h(t|x). Overall survival is therefore

    S(t | x) = (1 - pi(x)) + pi(x) * S_u(t | x)

and the likelihood contributions are

    observed at d:  pi(x) * f_u(d | x)                         [definitely susceptible]
    censored at H:  (1 - pi(x)) + pi(x) * S_u(H | x)           [cured, or just slow]

The censored term is the whole point: a censored event is no longer assumed to be
merely slow. It is a *mixture* of "cured" and "slow", and the model apportions it.

Fitted by EM, because the susceptible/cured label is unobserved for censored
events:

    E-step   w_i = 1 for an observed event -- it resolved, so it was susceptible.
             For a censored one, w_i = P(susceptible | survived to H), which is
             pi*S_u(H) / [(1-pi) + pi*S_u(H)].
    M-step   refit the cure logit on w, and the discrete hazard on the
             person-period rows weighted by w.

With a ~90% cure fraction, pi and the baseline hazard are only weakly separated:
an event that never resolves looks the same whether it was cured or merely very
slow. That weak separation makes the likelihood surface ridged, and EM lands in
the wrong basin from a neutral start -- measured, not feared. Initialising every
censored event at w=0.5 on data generated with pi=0.25 recovered pi=0.48 and
S_u(H)=0.42 at loglik -1514.0, while a low start recovered pi=0.27 and
S_u(H)=0.03 at **-1508.8**. The likelihood itself says the second is better.

So the fit runs from several starts and keeps the best log-likelihood, and
returns the full path so non-convergence shows up rather than being assumed away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from event_latency.models.hazard import (
    _design, hazard_grid, hazard_grid_design, to_person_period,
)

_EPS = 1e-12
_W_CLIP = 1e-3   # keeps the cure logit finite when there is no cure fraction


@dataclass
class MixtureCure:
    """A fitted mixture-cure model."""

    cure: object              # logit for pi(x): probability of being susceptible
    timing: object            # discrete hazard among susceptibles
    features: list[str]
    horizon: int
    loglik: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    init_used: float = float("nan")

    def susceptible_prob(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.cure.predict(_cure_design(frame, self.features)))

    def survival_curves(self, frame: pd.DataFrame) -> np.ndarray:
        """Overall S(t|x), including the cured mass that never resolves."""
        su = np.cumprod(
            1.0 - hazard_grid(self.timing, frame, self.features, self.horizon), axis=1
        )
        pi = self.susceptible_prob(frame)[:, None]
        return (1.0 - pi) + pi * su

    def conditional_curves(self, frame: pd.DataFrame) -> np.ndarray:
        """S_u(t|x) among susceptibles only -- the timing component alone."""
        return np.cumprod(
            1.0 - hazard_grid(self.timing, frame, self.features, self.horizon), axis=1
        )


def _cure_design(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = frame[features].astype(float).copy()
    X.insert(0, "const", 1.0)
    return X


def _loglik(pi, su_h, f_u, observed) -> float:
    """Observed-data log-likelihood, not the EM complete-data surrogate."""
    obs = np.log(np.clip(pi * f_u, _EPS, None))
    cen = np.log(np.clip((1.0 - pi) + pi * su_h, _EPS, None))
    return float(np.where(observed, obs, cen).sum())


def fit_mixture_cure(
    frame: pd.DataFrame,
    features: list[str],
    horizon: int,
    max_iter: int = 300,
    tol: float = 1e-7,
    inits: tuple[float, ...] = (0.01, 0.05),
) -> MixtureCure:
    """EM from several starts, keeping the best observed-data log-likelihood.

    Starts are all low, deliberately. The bad basin is always the high one, and
    comparing final likelihoods across runs that have *not* converged is
    meaningless -- it once handed the prize to init=0.5 on real data purely
    because that run was further along its own climb. Measured on a 1,200-event
    subsample, 60 iterations each:

        init   loglik      pi   S_u(H)
        0.02   -673.7   0.117    0.070      <- coherent, and best
        0.10   -676.5   0.144    0.216
        0.30   -680.4   0.324    0.564
        0.50   -682.6   0.516    0.731      <- degenerate

    A 9-unit spread, monotone in the start. The mixture is identified; it is EM
    that is slow, so `converged` must be checked before a fit is believed.
    """
    best: MixtureCure | None = None
    for init in inits:
        fit = _em(frame, features, horizon, init, max_iter, tol)
        if best is None or fit.loglik[-1] > best.loglik[-1]:
            best = fit
    return best


def _em(
    frame: pd.DataFrame,
    features: list[str],
    horizon: int,
    init_censored: float,
    max_iter: int,
    tol: float,
) -> MixtureCure:
    """One EM run. Returns the log-likelihood path so progress is inspectable."""
    pp = to_person_period(frame, features)
    Xt, Xc = _design(pp, features, horizon), _cure_design(frame, features)
    # Built once: it does not depend on the fitted model, and rebuilding it each
    # pass dominated the run time.
    Xg = hazard_grid_design(frame, features, horizon)
    n_events = len(frame)
    y_pp = pp["y"].to_numpy(dtype=float)
    event_id = pp["event_id"].to_numpy()
    observed = frame["observed"].to_numpy(dtype=bool)
    durations = frame["duration_bars"].to_numpy(dtype=int)
    rows = np.arange(len(frame))

    w = np.where(observed, 1.0, init_censored)
    path: list[float] = []
    cure = timing = None
    converged = False

    for iteration in range(1, max_iter + 1):
        # Clip before fitting the cure logit. With no cure fraction every w goes
        # to 1, the logit separates perfectly, and IRLS hits a singular matrix --
        # so the degenerate case crashed instead of degrading to a plain hazard
        # model. Clipping bounds the log-odds and keeps the fit finite.
        cure = sm.GLM(np.clip(w, _W_CLIP, 1 - _W_CLIP), Xc,
                      family=sm.families.Binomial()).fit()
        timing = sm.GLM(
            y_pp, Xt, family=sm.families.Binomial(), freq_weights=w[event_id]
        ).fit()

        pi = np.clip(np.asarray(cure.predict(Xc)), _EPS, 1 - _EPS)
        h = np.clip(
            np.asarray(timing.predict(Xg)).reshape(n_events, horizon + 1),
            _EPS, 1 - _EPS,
        )
        su = np.cumprod(1.0 - h, axis=1)

        # f_u(d) = S_u(d-1) * h(d); S_u(-1) is 1 for an event resolving at d=0
        prior = np.where(durations > 0, su[rows, np.maximum(durations - 1, 0)], 1.0)
        f_u = prior * h[rows, durations]
        su_h = su[:, -1]

        path.append(_loglik(pi, su_h, f_u, observed))
        w = np.where(observed, 1.0, pi * su_h / ((1.0 - pi) + pi * su_h))

        if len(path) > 1 and abs(path[-1] - path[-2]) < tol:
            converged = True
            break

    return MixtureCure(
        cure=cure, timing=timing, features=list(features), horizon=horizon,
        loglik=path, n_iter=iteration, converged=converged, init_used=init_censored,
    )
