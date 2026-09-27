"""Walk-forward fitting that persists what evaluation needs.

Fitting is the expensive part -- a mixture-cure EM can run for hundreds of
iterations -- while evaluation gets iterated. So each fold's out-of-sample
survival curves, and every model's coefficients and feature scaling, are written
to Parquet (never pickled). Metrics, slices and permutation importance are then
recomputed from those files without refitting; `curves_from_params` in the model
modules turns saved coefficients back into predictions.

    uv run python -m event_latency.eval.walkforward
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from event_latency.dataset import primary_item
from event_latency.eval.splits import walk_forward
from event_latency.features.build import MODEL_FEATURES
from event_latency.models.baselines import group_baseline, group_km_curves, km_on_grid
from event_latency.models.cure import _em
from event_latency.models.hazard import fit_discrete_hazard, survival_curves, to_person_period

FEATURES = list(MODEL_FEATURES)
_KEEP = ["ticker", "t0", "items", "item", "duration_bars", "observed", *FEATURES]


def _curve_columns(prefix: str, curves: np.ndarray) -> dict[str, np.ndarray]:
    return {f"{prefix}{t}": curves[:, t] for t in range(curves.shape[1])}


def run(
    frame: pd.DataFrame,
    horizon: int,
    *,
    n_folds: int = 5,
    initial_frac: float = 0.3,
    cure_max_iter: int = 1000,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(out-of-sample predictions, coefficients) across purged walk-forward folds.

    Predictions carry raw features for slicing, the item baseline's exit rate,
    the mixture-cure susceptible probability, and full survival curves
    S(0..horizon) for four models: overall Kaplan-Meier, Kaplan-Meier by item,
    discrete hazard, mixture-cure.
    """
    frame = frame.sort_values("t0").reset_index(drop=True)
    frame = frame.assign(item=frame["items"].map(primary_item))
    preds, params = [], []

    for k, (tr, te) in enumerate(walk_forward(frame["t0"], n_folds=n_folds, initial_frac=initial_frac)):
        train, test = frame.iloc[tr], frame.iloc[te]
        mu, sd = train[FEATURES].mean(), train[FEATURES].std().replace(0, 1.0)
        z_train = train.assign(**((train[FEATURES] - mu) / sd))
        z_test = test.assign(**((test[FEATURES] - mu) / sd))

        haz = fit_discrete_hazard(to_person_period(z_train, FEATURES), FEATURES, horizon=horizon)
        cure = _em(z_train, FEATURES, horizon, 0.01, max_iter=cure_max_iter, tol=1e-6)
        log(f"  fold {k}: train {len(train):,} ({int(train.observed.sum())} obs), "
            f"test {len(test):,} ({int(test.observed.sum())} obs), "
            f"cure EM {cure.n_iter} iters, converged={cure.converged}")

        overall = km_on_grid(train["duration_bars"], train["observed"], horizon)
        preds.append(pd.DataFrame({
            "fold": k,
            **{c: test[c].to_numpy() for c in _KEEP},
            "item_rate": group_baseline(train, "item", horizon, apply_to=test),
            "cure_pi": cure.susceptible_prob(z_test),
            **_curve_columns("km_", np.tile(overall, (len(test), 1))),
            **_curve_columns("itemkm_", group_km_curves(train, "item", test, horizon)),
            **_curve_columns("haz_", survival_curves(haz, z_test, FEATURES, horizon)),
            **_curve_columns("cure_", cure.survival_curves(z_test)),
        }))
        for model, series in [("hazard", haz.params), ("cure_pi", cure.cure.params),
                              ("cure_timing", cure.timing.params),
                              ("scale_mu", mu), ("scale_sd", sd)]:
            params.append(pd.DataFrame({"fold": k, "model": model,
                                        "term": series.index, "value": series.to_numpy()}))
        params.append(pd.DataFrame({"fold": k, "model": "cure_fit", "term": ["converged", "n_iter"],
                                    "value": [float(cure.converged), float(cure.n_iter)]}))

    return pd.concat(preds, ignore_index=True), pd.concat(params, ignore_index=True)


def main() -> int:
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load(Path("config/config.yaml").read_text())
    frame = pd.read_parquet("data/processed/events_in_session.parquet")
    print(f"walk-forward on {len(frame):,} events", flush=True)
    preds, params = run(frame, cfg["label"]["horizon_bars"], log=lambda s: print(s, flush=True))

    out = Path("data/interim")
    preds.to_parquet(out / "detection_oos.parquet")
    params.to_parquet(out / "detection_params.parquet")
    print(f"saved {len(preds):,} out-of-sample predictions and {len(params):,} coefficients",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
