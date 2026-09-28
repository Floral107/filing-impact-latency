"""The headline tables from the saved walk-forward outputs: C-index with the null, and timing.

Reads detection_oos.parquet / detection_params.parquet (python -m
event_latency.eval.walkforward). The only refits are the null test's: the plain
hazard model on training labels shuffled within calendar weeks, scored on the
untouched test fold.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from event_latency.eval.metrics import cluster_bootstrap, within_fold_rank_corr
from event_latency.eval.splits import session_dates, walk_forward
from event_latency.eval.walkforward import FEATURES
from event_latency.models import hazard as hazard_model
from event_latency.models.baselines import concordance

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/interim")
H = 35
lines: list[str] = []


def say(s=""):
    lines.append(s)
    (OUT / "final_results.txt").write_text("\n".join(lines), encoding="utf-8")


oos = pd.read_parquet(OUT / "detection_oos.parquet")
params = pd.read_parquet(OUT / "detection_params.parquet")
d, o, fold = oos.duration_bars.to_numpy(int), oos.observed.to_numpy(bool), oos.fold.to_numpy()
FOLDS = np.unique(fold)
days = session_dates(oos.t0).to_numpy()
rng = np.random.default_rng(0)


def param(k, model):
    p = params[(params.fold == k) & (params.model == model)]
    return pd.Series(p["value"].to_numpy(), index=p["term"].to_numpy())


def curves(prefix, m):
    return oos.loc[m, [f"{prefix}{t}" for t in range(H + 1)]].to_numpy()


# --- null test: shuffle training labels within weeks, refit the hazard model ---
frame = pd.read_parquet("data/processed/events_in_session.parquet").sort_values("t0").reset_index(drop=True)
dates = session_dates(frame["t0"])
null_c = {}
for k, (tr, te) in enumerate(walk_forward(frame["t0"], n_folds=5, initial_frac=0.3)):
    train, test = frame.iloc[tr].copy(), frame.iloc[te].copy()
    mu, sd = train[FEATURES].mean(), train[FEATURES].std().replace(0, 1.0)
    train[FEATURES], test[FEATURES] = (train[FEATURES] - mu) / sd, (test[FEATURES] - mu) / sd
    week = dates.iloc[tr].dt.to_period("W").to_numpy()
    order = np.arange(len(train))
    for wk in np.unique(week):
        idx = np.flatnonzero(week == wk)
        order[idx] = rng.permutation(idx)
    train["duration_bars"] = train["duration_bars"].to_numpy()[order]
    train["observed"] = train["observed"].to_numpy()[order]
    fit = hazard_model.fit_discrete_hazard(hazard_model.to_person_period(train, FEATURES), FEATURES, horizon=H)
    s = hazard_model.survival_curves(fit, test, FEATURES, H)
    null_c[k] = concordance(test.duration_bars, test.observed, -s.sum(axis=1))

rows = []
for k in FOLDS:
    m = fold == k
    rows.append({"fold": k, "test_from": str(pd.Timestamp(days[m].min()).date()), "n": int(m.sum()),
                 "resolved": int(o[m].sum()),
                 "item": concordance(d[m], o[m], oos.loc[m, "item_rate"]),
                 "hazard": concordance(d[m], o[m], -curves("haz_", m).sum(axis=1)),
                 "cure": concordance(d[m], o[m], -curves("cure_", m).sum(axis=1)),
                 "null": null_c[k], "converged": bool(param(k, "cure_fit")["converged"]),
                 "n_iter": int(param(k, "cure_fit")["n_iter"])})
c = pd.DataFrame(rows)
say("C-INDEX PER FOLD (purged walk-forward)")
say(c.to_string(index=False, float_format="{:.4f}".format))
say(f"mean: item {c.item.mean():.4f}  hazard {c.hazard.mean():.4f}  cure {c.cure.mean():.4f}  "
    f"null {c.null.mean():.4f}")
for name in ("hazard", "cure"):
    diff = (c[name] - c["item"]).to_numpy()
    t, p = stats.ttest_1samp(diff, 0.0)
    say(f"  {name} vs item: {diff.mean():+.4f}, better in {int((diff > 0).sum())}/5, t={t:+.2f}, p={p:.3f}")
say()

# --- timing among resolved events ---------------------------------------------
timing_rms = np.empty(len(oos))
for k in FOLDS:
    m = fold == k
    raw = oos.loc[m]
    z = raw.assign(**((raw[FEATURES] - param(k, "scale_mu")[FEATURES]) / param(k, "scale_sd")[FEATURES]))
    timing_rms[m] = hazard_model.curves_from_params(z, FEATURES, H, param(k, "cure_timing")).sum(axis=1)
haz_rms = curves("haz_", np.ones(len(oos), dtype=bool)).sum(axis=1)

r = np.flatnonzero(o)
dur, rf, rdays = d[r], fold[r], days[r]
say(f"TIMING: {len(r)} resolved out-of-sample events on {len(np.unique(rdays))} days")
say(f"  {'model':<28}{'rho':>8}{'95% CI, days resampled':>26}{'perm p':>8}")
for name, pred in [("mixture-cure, timing part", timing_rms[r]), ("plain hazard", haz_rms[r])]:
    stat = lambda idx, p=pred: within_fold_rank_corr(p[idx], dur[idx], rf[idx])
    rho = stat(np.arange(len(r)))
    boot = cluster_bootstrap(stat, rdays, 2000, rng)
    null = []
    for _ in range(2000):
        shuffled = dur.copy()
        for f in np.unique(rf):
            ix = np.flatnonzero(rf == f)
            shuffled[ix] = rng.permutation(dur[ix])
        null.append(within_fold_rank_corr(pred, shuffled, rf))
    p = float((np.abs(null) >= abs(rho)).mean())
    say(f"  {name:<28}{rho:>+8.4f}    [{np.nanpercentile(boot, 2.5):+.3f}, "
        f"{np.nanpercentile(boot, 97.5):+.3f}]{p:>12.3f}")
say("done")
