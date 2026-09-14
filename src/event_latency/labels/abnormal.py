"""Abnormal returns and cumulative abnormal returns.

A stock that rose 3% on a day the market rose 3% reacted to nothing. The market
model separates the two: fit alpha and beta on a window BEFORE the event, use
them to predict the return that would have happened anyway, and keep the
residual.

    r_it = alpha_i + beta_i * r_mt + e_it        (fit on the estimation window)
    AR_it = r_it - (alpha_i + beta_i * r_mt)     (applied to the event window)
    CAR_i(0,tau) = sum of AR over [0, tau]

The estimation window stops 30 trading days short of the event. Information
leaks and prices run up ahead of announcements; if that drift sat inside the
fit, beta would absorb the very movement we are trying to measure and the
residual would erase it.

Single-factor by design for v0. A large-cap proxy leaves systematic size
exposure in the residual of a mid-cap stock, which is what SMB would capture --
so the residuals get tested for factor structure before we decide whether
Fama-French is needed. See NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketModel:
    alpha: float
    beta: float
    resid_sd: float
    r_squared: float
    n_obs: int


def returns(bars: pd.DataFrame) -> pd.Series:
    """Simple daily returns from adjusted closes."""
    return bars["close"].pct_change(fill_method=None).dropna()


def fit_market_model(stock: pd.Series, market: pd.Series) -> MarketModel:
    """OLS of stock returns on market returns over their common dates.

    Aligns on the intersection of dates. A silent misalignment here -- one
    series holding a session the other lacks -- would pair each return with
    the wrong day's market move and quietly destroy beta.
    """
    aligned = pd.concat({"stock": stock, "market": market}, axis=1, sort=True).dropna()
    if len(aligned) < 30:
        raise ValueError(f"only {len(aligned)} overlapping observations; need >=30")

    x, y = aligned["market"].to_numpy(), aligned["stock"].to_numpy()
    beta, alpha = np.polyfit(x, y, 1)
    resid = y - (alpha + beta * x)
    ss_tot = float(((y - y.mean()) ** 2).sum())

    return MarketModel(
        alpha=float(alpha),
        beta=float(beta),
        # ddof=2: two parameters were estimated from this same data
        resid_sd=float(resid.std(ddof=2)),
        r_squared=float(1 - (resid**2).sum() / ss_tot) if ss_tot else float("nan"),
        n_obs=len(aligned),
    )


def estimation_window(
    sessions: pd.DatetimeIndex, day0, start: int = -250, end: int = -30
) -> pd.DatetimeIndex:
    """Trading sessions in `[day0+start, day0+end)`, counted in sessions."""
    i = sessions.get_loc(pd.Timestamp(day0))
    return sessions[max(0, i + start) : i + end]


def abnormal_returns(
    stock: pd.Series, market: pd.Series, model: MarketModel
) -> pd.Series:
    aligned = pd.concat({"stock": stock, "market": market}, axis=1, sort=True).dropna()
    predicted = model.alpha + model.beta * aligned["market"]
    return (aligned["stock"] - predicted).rename("ar")


def car(ar: pd.Series) -> pd.Series:
    """Cumulative abnormal return, running from the first day of `ar`."""
    return ar.cumsum().rename("car")
