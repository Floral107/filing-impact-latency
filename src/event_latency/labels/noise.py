"""The per-stock noise band: how far this stock's CAR wanders without news.

    sigma_i(tau) = sigma_i(1) * sqrt(tau)

with sigma_i(1) the sd of the stock's daily abnormal returns over its own
pre-event window. `k` is then calibrated by null simulation so that the *path*
false-exit rate over [0,H] hits a target -- see labels/calibrate.

**Why not a per-stock empirical band.** Abnormal returns carry mild negative
autocorrelation (measured lag-1 -0.023; below -0.05 in 40% of windows), which is
bid-ask bounce (Roll 1984). Real CAR therefore grows *slower* than sqrt(tau):
the empirical ratio rho = sd(CAR_tau)/(sigma*sqrt(tau)) is ~0.88 at tau=20. That
looks like a reason to measure sigma_i(tau) directly from overlapping windows,
and this module originally did. Measurement killed it:

    split-half agreement across 230 estimation windows, tau=20
        sigma_i(1)  log-corr 0.790   <- persistent, worth estimating per stock
        rho_i       log-corr 0.089   <- noise

The observed per-stock spread in rho (0.55-1.10) is estimation noise, not real
variation: with 220 sessions there are only ~11 independent 20-day windows.
Estimating it per stock made the band move ~35% between halves of the same
window, which would move labels for every event near the threshold.

So rho is a pooled constant close to 1, and a constant multiplying the whole
band is exactly what a calibrated `k` already is. Folding it into k costs the
per-stock variation we just showed is noise, and buys a band resting on ~220
independent observations instead of ~11.

`car_sd` stays as the measurement tool that validates this, not as the band.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import pandas as pd

_MIN_WINDOWS = 30


def daily_sd(ar: pd.Series) -> float:
    """sigma_i(1) -- the scale of this stock's daily abnormal returns."""
    if len(ar) < _MIN_WINDOWS:
        raise ValueError(f"only {len(ar)} abnormal returns; need >={_MIN_WINDOWS}")
    return float(ar.std(ddof=1))


def noise_band(ar: pd.Series, taus: Iterable[int]) -> pd.Series:
    """sigma_i(tau) for each tau -- the widening band the CAR path must clear."""
    sd = daily_sd(ar)
    return pd.Series(
        {t: sd * math.sqrt(t) for t in taus}, name="sigma", dtype=float
    ).rename_axis("tau")


def car_sd(ar: pd.Series, tau: int) -> float:
    """Empirical sd of overlapping `tau`-session CARs.

    Diagnostic only. Reliable in aggregate, far too noisy per stock to be a
    band -- see the module docstring.
    """
    if tau < 1:
        raise ValueError(f"tau must be >= 1, got {tau}")
    sums = ar if tau == 1 else ar.rolling(tau).sum().dropna()
    if len(sums) < _MIN_WINDOWS:
        raise ValueError(f"only {len(sums)} windows of length {tau}; need >={_MIN_WINDOWS}")
    return float(sums.std(ddof=1))
