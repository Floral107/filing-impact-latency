"""Recover the signal latency distribution from a noise-contaminated one.

Roughly half of in-session detections are false positives, and they are not
neutral: placebo exits follow the Brownian-bridge pattern and spread late across
the window, so contamination biases the measured latency *upward*. The observed
exit-time distribution is a two-component mixture

    observed(t) = p * signal(t) + (1 - p) * null(t)

where `null` is measured directly from placebo windows rather than assumed, and
`p` is identified by the excess exit rate over the null:

    p = (R - F) / R

with R the exit rate among real events and F the calibrated false-exit rate. The
reasoning: of R events per 100 that exit, F are the rate a no-impact event exits
at anyway, so R - F is excess attributable to real impact.

This assigns *all* null-rate exits to the null component, including any that
happen to sit on genuinely-impacted events. That is conservative -- it understates
p, so the correction is if anything too small.

Subtraction can drive bins negative where the null over-explains the observation.
That is model misfit, not something to hide, so `deconvolve` returns the negative
mass it had to clip alongside the result.
"""

from __future__ import annotations

import numpy as np


def signal_fraction(real_exit_rate: float, null_exit_rate: float) -> float:
    """p -- the share of observed exits attributable to real impact."""
    if not 0 < real_exit_rate <= 1:
        raise ValueError(f"real exit rate must be in (0,1], got {real_exit_rate}")
    if real_exit_rate <= null_exit_rate:
        return 0.0            # no excess over noise: nothing is identified
    return (real_exit_rate - null_exit_rate) / real_exit_rate


def _as_density(counts) -> np.ndarray:
    x = np.asarray(counts, dtype=float)
    total = x.sum()
    if total <= 0:
        raise ValueError("histogram is empty")
    return x / total


def deconvolve(observed, null, p: float) -> tuple[np.ndarray, float]:
    """Return (signal density, clipped negative mass).

    The negative mass is the diagnostic: large values mean the mixture model
    does not fit and the recovered distribution should not be trusted.
    """
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0,1], got {p}")
    obs, nul = _as_density(observed), _as_density(null)
    if len(obs) != len(nul):
        raise ValueError(f"histograms differ in length: {len(obs)} vs {len(nul)}")

    raw = (obs - (1 - p) * nul) / p
    negative_mass = float(-raw[raw < 0].sum())
    signal = np.clip(raw, 0.0, None)
    return signal / signal.sum(), negative_mass
