import numpy as np
import pytest

from event_latency.labels.deconvolve import deconvolve, signal_fraction


def test_signal_fraction_is_the_excess_over_null():
    assert signal_fraction(0.10, 0.05) == pytest.approx(0.5)
    assert signal_fraction(0.20, 0.05) == pytest.approx(0.75)


def test_no_excess_over_null_identifies_nothing():
    assert signal_fraction(0.05, 0.05) == 0.0
    assert signal_fraction(0.03, 0.05) == 0.0


def test_recovers_a_mixture_we_built_ourselves():
    """The only test that proves the arithmetic rather than exercising it."""
    signal = np.array([0.70, 0.20, 0.07, 0.03])
    null = np.array([0.10, 0.20, 0.30, 0.40])
    p = 0.5
    observed = p * signal + (1 - p) * null

    got, negative = deconvolve(observed, null, p)
    assert np.allclose(got, signal, atol=1e-9)
    assert negative == pytest.approx(0.0)


def test_pure_signal_passes_through_unchanged():
    obs = np.array([0.6, 0.3, 0.1])
    got, _ = deconvolve(obs, np.array([0.25, 0.25, 0.5]), p=1.0)
    assert np.allclose(got, obs)


def test_contamination_biases_late_so_correction_must_shift_mass_early():
    """Placebo exits spread late. Subtracting them must move mass toward bar 0."""
    null = np.array([0.10, 0.20, 0.30, 0.40])
    observed = np.array([0.40, 0.25, 0.20, 0.15])
    got, _ = deconvolve(observed, null, p=0.5)
    assert got[0] > observed[0]
    assert got[-1] < observed[-1]


def test_negative_mass_is_reported_not_hidden():
    """Where the null over-explains the observation the model misfits."""
    null = np.array([0.1, 0.9])
    observed = np.array([0.9, 0.1])
    got, negative = deconvolve(observed, null, p=0.5)
    assert negative > 0
    assert np.all(got >= 0) and got.sum() == pytest.approx(1.0)


def test_mismatched_histogram_lengths_are_rejected():
    with pytest.raises(ValueError, match="differ in length"):
        deconvolve([1, 2, 3], [1, 2], p=0.5)


def test_an_empty_histogram_raises():
    with pytest.raises(ValueError, match="histogram is empty"):
        deconvolve([0, 0], [1, 1], p=0.5)
