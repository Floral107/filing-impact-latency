import numpy as np
import pandas as pd
import pytest

from event_latency.eval.splits import walk_forward
from event_latency.eval.walkforward import FEATURES, run


def _frame(n=900, seed=0):
    """Random events over ~300 days, with early censoring mixed in."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "ticker": "AAA",
        "t0": pd.date_range("2024-01-02 11:00", periods=n, freq="8h", tz="America/New_York"),
        "items": rng.choice(["2.02", "7.01,9.01", "8.01"], n),
        "duration_bars": rng.integers(0, 13, n).astype(float),
        "observed": rng.random(n) < 0.3,
        **{f: rng.normal(0, 1, n) for f in FEATURES},
    })


def test_every_test_fold_event_gets_curves_from_every_model():
    frame = _frame()
    preds, params = run(frame, 12, cure_max_iter=20, log=lambda s: None)

    folds = walk_forward(frame.sort_values("t0")["t0"], n_folds=5, initial_frac=0.3)
    assert len(preds) == sum(len(te) for _, te in folds)
    for prefix in ("km_", "itemkm_", "haz_", "cure_"):
        assert {f"{prefix}0", f"{prefix}12"} <= set(preds.columns)
    assert set(params["model"]) >= {"hazard", "cure_pi", "cure_timing", "scale_mu", "scale_sd"}


def test_feature_scaling_comes_from_training_rows_only():
    """Scaling with test-fold statistics would leak the test period into the fit."""
    frame = _frame(seed=1)
    _, params = run(frame, 12, cure_max_iter=20, log=lambda s: None)

    ordered = frame.sort_values("t0").reset_index(drop=True)
    train0 = walk_forward(ordered["t0"], n_folds=5, initial_frac=0.3)[0][0]
    saved = params.query("fold == 0 and model == 'scale_mu' and term == 'runup_5d'")["value"]
    assert saved.iloc[0] == pytest.approx(ordered.iloc[train0]["runup_5d"].mean(), rel=1e-12)


def test_predicted_curves_are_survival_curves():
    preds, _ = run(_frame(seed=2), 12, cure_max_iter=20, log=lambda s: None)
    for prefix in ("km_", "itemkm_", "haz_", "cure_"):
        s = preds[[f"{prefix}{t}" for t in range(13)]].to_numpy()
        assert ((s >= 0) & (s <= 1)).all()
        assert (np.diff(s, axis=1) <= 1e-9).all()
