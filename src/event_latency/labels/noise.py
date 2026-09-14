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

import numpy as np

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


# --- intraday -------------------------------------------------------------
#
# Hourly bars are not exchangeable, so sigma*sqrt(n) does not apply. Slot 0
# carries the overnight gap -- one bar of elapsed trading time holding ~17.5
# hours of calendar risk -- the final slot spans 30 minutes, and intraday
# volatility is U-shaped besides. The band must accumulate the variance of the
# specific bars a path actually passes through.

_MIN_PER_SLOT = 30


def variance_profile(ar: pd.Series, slots: pd.Series, n_slots: int) -> np.ndarray:
    """Variance of abnormal returns by slot-of-day.

    Raises if any slot is thinly observed. A stock that does not trade in some
    hour has no variance to estimate there, and it is exactly the population
    where hourly labels are least trustworthy -- so this excludes rather than
    silently imputes.
    """
    grouped = ar.groupby(slots.reindex(ar.index))
    counts = grouped.count().reindex(range(n_slots), fill_value=0)
    thin = counts[counts < _MIN_PER_SLOT]
    if len(thin):
        raise ValueError(
            f"slots {list(thin.index)} have <{_MIN_PER_SLOT} observations "
            f"(counts {list(thin)}); the stock does not trade every hour"
        )
    return grouped.var(ddof=1).reindex(range(n_slots)).to_numpy()


def cumulative_band(profile: np.ndarray, slots) -> np.ndarray:
    """sigma(1..n) for a path whose bars occupy `slots`, in order.

    Slots come from the real bars rather than being assumed to advance
    modularly, so a session missing a bar still gets the right band.
    """
    var = np.asarray(profile, dtype=float)[np.asarray(slots, dtype=int)]
    if np.any(~np.isfinite(var)) or np.any(var <= 0):
        raise ValueError("variance profile contains a non-positive or missing slot")
    return np.sqrt(np.cumsum(var))
