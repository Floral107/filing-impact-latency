"""The first-crossing latency label.

The CAR path is compared against a widening band, sigma_i(tau) = sigma_i(1)*sqrt(tau):

    tau_i = first session n where |CAR(0,n)| >= k * sigma_i(1) * sqrt(n)

Dividing through by the band gives the *normalised* path

    z_n = |CAR(0,n)| / (sigma_i(1) * sqrt(n))

which is the same path measured in band-widths. Two things fall out of that:
crossing at level k means `z_n >= k`, and the smallest k at which a path ever
crosses is simply `max(z)`. So one pass over a path answers the question for
every k at once, which is what makes calibration cheap.

An event that never crosses within H is **right-censored at H**, not missing and
not equal to H. That is the whole reason Phase 4 needs survival models, and it is
also the no-impact class -- the same observation wearing a different name.

Sessions are the natural unit here. SPEC decision 5 stores durations in elapsed
trading hours so that v1 intraday refines resolution without a schema change;
SESSION_HOURS is that conversion, applied once where the dataset is assembled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_HOURS = 6.5


def sqrt_band(sigma1: float, n: int) -> np.ndarray:
    """The homoskedastic band sigma(1..n) = sigma1 * sqrt(n). Daily bars."""
    if sigma1 <= 0:
        raise ValueError(f"sigma1 must be positive, got {sigma1}")
    return sigma1 * np.sqrt(np.arange(1, n + 1))


def normalised_path(ar: pd.Series | np.ndarray, band: np.ndarray) -> np.ndarray:
    """|CAR| measured in band-widths: z_n = |CAR(0,n)| / band[n].

    `band` is sigma(1..n), one entry per session/bar. Daily bars use
    `sqrt_band`; hourly bars use `noise.cumulative_band`, because slot 0 carries
    the overnight gap and bars are not exchangeable.
    """
    car = np.cumsum(np.asarray(ar, dtype=float))
    band = np.asarray(band, dtype=float)
    if len(band) != len(car):
        raise ValueError(f"band has {len(band)} entries for {len(car)} returns")
    if np.any(band <= 0):
        raise ValueError("band must be strictly positive")
    return np.abs(car) / band


def first_crossing(z: np.ndarray, k: float) -> int | None:
    """Index of the first session where the normalised path reaches `k`."""
    hit = np.flatnonzero(z >= k)
    return int(hit[0]) if hit.size else None


def label_path(z: np.ndarray, k: float, h: int) -> tuple[int, bool]:
    """(sessions elapsed, observed) for one event, right-censored at `h`."""
    crossing = first_crossing(z[: h + 1], k)
    return (h, False) if crossing is None else (crossing, True)


def crossing_level(z: np.ndarray, h: int) -> float:
    """The smallest k at which this path crosses within `h`. `max(z)`.

    Calibration is then a quantile: the exit rate at level k across many paths
    is the fraction whose crossing_level is >= k.
    """
    return float(np.max(z[: h + 1]))


def calibrate_k(levels: np.ndarray, target_exit_rate: float = 0.05) -> float:
    """The k whose false-exit rate over the null paths equals the target."""
    if not 0 < target_exit_rate < 1:
        raise ValueError(f"target must be in (0,1), got {target_exit_rate}")
    return float(np.quantile(np.asarray(levels, dtype=float), 1 - target_exit_rate))
