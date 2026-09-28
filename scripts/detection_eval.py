"""Phase 5 step 4: detection, evaluated from the saved walk-forward predictions.

Reads data/interim/detection_oos.parquet and detection_params.parquet (written by
`python -m event_latency.eval.walkforward`), never refits.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"          # one core: the FL runs have priority
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from event_latency.eval import plots
from event_latency.eval.metrics import (
    brier_scores, calibration_table, censoring_survival, cluster_bootstrap, integrated_brier,
    time_auc,
)
from event_latency.eval.splits import session_dates
from event_latency.eval.walkforward import FEATURES
from event_latency.models import cure as cure_model
from event_latency.models import hazard as hazard_model
from event_latency.models.baselines import km_at

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/interim")   # argv: dry runs
LOG = OUT / "detection_eval.txt"
lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)
    LOG.write_text("\n".join(lines), encoding="utf-8")


H = 35
TIMES = {0: "first bar", 6: "~1 session", 13: "~2 sessions", 35: "horizon"}
oos = pd.read_parquet(OUT / "detection_oos.parquet")
params = pd.read_parquet(OUT / "detection_params.parquet")
MODELS = {"KM": "km_", "item KM": "itemkm_", "hazard": "haz_", "mixture-cure": "cure_"}
curves = {m: oos[[f"{p}{t}" for t in range(H + 1)]].to_numpy() for m, p in MODELS.items()}
d = oos["duration_bars"].to_numpy(dtype=int)
o = oos["observed"].to_numpy(dtype=bool)
fold = oos["fold"].to_numpy()
FOLDS = np.unique(fold)
days = session_dates(oos["t0"]).to_numpy()
rng = np.random.default_rng(0)
# Censoring weights are estimated within each primary item: a later filing cuts
# off 7.01s about twice as often as earnings, and item also predicts resolution.
stratum = oos["item"].where(oos["item"].isin(["2.02", "7.01", "8.01", "5.02", "1.01"]), "other").to_numpy()


def param(k, model):
    p = params[(params.fold == k) & (params.model == model)]
    return pd.Series(p["value"].to_numpy(), index=p["term"].to_numpy())


converged = {k: bool(param(k, "cure_fit")["converged"]) for k in FOLDS}

# --- 0. the saved coefficients reproduce the saved predictions ----------------
# Permutation importance below rebuilds predictions from coefficients, so they
# must match what the fitted models produced.
say("0. Curves rebuilt from saved coefficients vs the fitted models' curves, max |dS| per fold")
for k in FOLDS:
    m = fold == k
    raw = oos.loc[m]
    z = raw.assign(**((raw[FEATURES] - param(k, "scale_mu")[FEATURES]) / param(k, "scale_sd")[FEATURES]))
    rebuilt_c = cure_model.curves_from_params(z, FEATURES, H, param(k, "cure_pi"), param(k, "cure_timing"))
    rebuilt_h = hazard_model.curves_from_params(z, FEATURES, H, param(k, "hazard"))
    err = max(np.abs(rebuilt_c - curves["mixture-cure"][m]).max(), np.abs(rebuilt_h - curves["hazard"][m]).max())
    say(f"   fold {k}: {err:.1e}")
say()

# --- 1. is censoring independent of the features? -----------------------------
early = ~o & (d < H)
say("1. The weights assume being cut off early is unrelated to the event. Early-censored share:")
say(f"   overall {early.mean():.1%} of {len(oos):,} out-of-sample events; "
    f"G(35) per fold " + ", ".join(f"{censoring_survival(d[fold == k], o[fold == k])[H]:.2f}" for k in FOLDS))
for name, key in [("primary item", oos["item"]),
                  ("liquidity tercile", pd.qcut(oos["log_dollar_volume"], 3, labels=["low", "mid", "high"])),
                  ("volatility tercile", pd.qcut(oos["realised_vol_20d"], 3, labels=["low", "mid", "high"]))]:
    rates = pd.Series(early).groupby(key.to_numpy()).agg(["mean", "size"])
    say(f"   by {name}: " + ", ".join(f"{i} {r['mean']:.0%} (n={int(r['size'])})" for i, r in rates.iterrows()))
say()

# --- 2. per-fold detection metrics --------------------------------------------
rows = []
for k in FOLDS:
    m = fold == k
    s = stratum[m]
    for name, c in curves.items():
        row = {"fold": k, "model": name, "ibs": integrated_brier(c[m], d[m], o[m], s),
               "brier_35": brier_scores(c[m], d[m], o[m], [H], s)[0],
               "ibs_pooled_g": integrated_brier(c[m], d[m], o[m]),
               "auc_35_pooled_g": time_auc(1 - c[m, H], d[m], o[m], H)}
        for t in TIMES:
            row[f"auc_{t}"] = time_auc(1 - c[m, t], d[m], o[m], t, s)
        rows.append(row)
per_fold = pd.DataFrame(rows)
km_ibs = per_fold[per_fold.model == "KM"].set_index("fold")["ibs"]
per_fold["bss"] = 1 - per_fold["ibs"] / per_fold["fold"].map(km_ibs)
per_fold.to_parquet(OUT / "detection_per_fold.parquet")

say("2. Detection out of sample, per fold. AUC(t): P(an event resolved by bar t outranks one")
say("   known unresolved through t). IBS: IPCW Brier averaged over bars 0-35 (lower is better).")
say("   BSS: 1 - IBS/IBS(overall KM), the share of the no-covariate Brier error removed.")
say("   Censoring weights estimated within each primary item throughout.")
for k in FOLDS:
    m = fold == k
    say(f"   fold {k}: {m.sum():,} events, {int(o[m].sum())} resolved "
        f"({int((o[m] & (d[m] == 0)).sum())} at bar 0), cure EM converged={converged[k]}")
    say(f"     {'model':<14}" + "".join(f"{'AUC ' + str(t):>9}" for t in TIMES) + f"{'IBS':>9}{'BSS':>8}")
    for _, r in per_fold[per_fold.fold == k].iterrows():
        say(f"     {r.model:<14}" + "".join(f"{r[f'auc_{t}']:>9.4f}" for t in TIMES)
            + f"{r.ibs:>9.5f}{r.bss:>+8.2%}")
say()
say("   mean across folds (sd across folds)")
say(f"     {'model':<14}" + "".join(f"{'AUC ' + str(t):>16}" for t in TIMES) + f"{'IBS':>18}{'BSS':>9}")
for name in MODELS:
    g = per_fold[per_fold.model == name]
    say(f"     {name:<14}" + "".join(f"{g[f'auc_{t}'].mean():>9.4f} ({g[f'auc_{t}'].std():.3f})" for t in TIMES)
        + f"{g.ibs.mean():>10.5f} ({g.ibs.std():.4f}){g.bss.mean():>+9.2%}")
say()
say("   sensitivity: the same fold means with one pooled censoring curve instead")
for name in MODELS:
    g = per_fold[per_fold.model == name]
    say(f"     {name:<14} AUC 35 {g.auc_35.mean():.4f} per item vs {g.auc_35_pooled_g.mean():.4f} pooled;"
        f"  IBS {g.ibs.mean():.5f} vs {g.ibs_pooled_g.mean():.5f}")
say()
say("   paired across the 5 folds, against the item KM baseline")
for name in ("hazard", "mixture-cure"):
    for metric, better in [(f"auc_{t}", 1) for t in TIMES] + [("ibs", -1)]:
        a = per_fold[per_fold.model == name].set_index("fold")[metric]
        b = per_fold[per_fold.model == "item KM"].set_index("fold")[metric]
        diff = (a - b).to_numpy()
        t_stat, p = stats.ttest_1samp(diff, 0.0)
        say(f"     {name:<13} {metric:<7} diff {diff.mean():>+9.5f}  better in "
            f"{int((better * diff > 0).sum())}/5  t={t_stat:+.2f} p={p:.3f}")
say()

# --- 3. day-clustered uncertainty on the fold-mean differences -----------------
def fold_mean(idx, fn):
    return float(np.mean([fn(ix) for ix in (idx[fold[idx] == k] for k in FOLDS)]))


def auc_gap(a, b, t):
    return lambda ix: (time_auc(1 - curves[a][ix, t], d[ix], o[ix], t, stratum[ix])
                       - time_auc(1 - curves[b][ix, t], d[ix], o[ix], t, stratum[ix]))


def ibs_gap(a, b):
    return lambda ix: (integrated_brier(curves[a][ix], d[ix], o[ix], stratum[ix])
                       - integrated_brier(curves[b][ix], d[ix], o[ix], stratum[ix]))


say("3. Fold-mean differences vs item KM, 95% CI resampling whole days (1,000 draws)")
for name in ("hazard", "mixture-cure"):
    for label, fn in [("AUC 6", auc_gap(name, "item KM", 6)), ("AUC 35", auc_gap(name, "item KM", H)),
                      ("IBS", ibs_gap(name, "item KM"))]:
        point = fold_mean(np.arange(len(oos)), fn)
        boot = cluster_bootstrap(lambda idx, f=fn: fold_mean(idx, f), days, 1000, rng)
        say(f"   {name:<13} {label:<7} {point:>+9.5f}  [{np.percentile(boot, 2.5):+.5f}, "
            f"{np.percentile(boot, 97.5):+.5f}]")
say()

# --- 4. calibration ------------------------------------------------------------
say("4. Calibration, pooled out of sample: predicted vs observed (1 - KM) chance of resolving")
cal = {}
for t in (6, H):
    for name in ("item KM", "hazard", "mixture-cure"):
        tab = calibration_table(curves[name], d, o, t, n_bins=10)
        cal[(t, name)] = tab
        say(f"   by bar {t}, {name}: " + "  ".join(f"{r.predicted:.3f}/{r.observed:.3f}" for r in tab.itertuples()))
say("   per fold, by bar 35, mean predicted vs observed:")
for k in FOLDS:
    m = fold == k
    obs = 1 - km_at(d[m], o[m], H)
    say(f"     fold {k}: observed {obs:.3f}; predicted " + ", ".join(
        f"{n} {1 - curves[n][m, H].mean():.3f}" for n in ("item KM", "hazard", "mixture-cure")))
say()

# --- 5. slices -----------------------------------------------------------------
def within_fold_pct(x):
    return pd.Series(x).groupby(fold).rank(pct=True).to_numpy()


risk_pct = {n: within_fold_pct(1 - curves[n][:, H]) for n in ("item KM", "hazard", "mixture-cure")}
per_day = pd.Series(days).map(pd.Series(days).value_counts()).to_numpy()
hour = oos["hour_of_day"].to_numpy()
SLICES = {
    "primary item": pd.Series(stratum),
    "time of day": pd.Series(np.select([hour < 10.5, hour < 14], ["9:30-10:30", "10:30-14:00"], "14:00-16:00")),
    "liquidity": pd.qcut(oos["log_dollar_volume"], 3, labels=["low", "mid", "high"]).astype(str),
    "volatility": pd.qcut(oos["realised_vol_20d"], 3, labels=["low", "mid", "high"]).astype(str),
    "Friday": pd.Series(np.where(oos["is_friday"] > 0, "Friday", "Mon-Thu")),
    "same-day events in sample": pd.Series(np.select([per_day <= 5, per_day <= 15], ["1-5", "6-15"], ">15")),
}
say("5. Slices (pooled, risk ranked within fold). AUC 35 of the cure model, 95% CI by days;")
say("   within one item the item baseline is a constant, so its AUC there is 0.5 by construction;")
say("   'other' pools several items, which the baseline can still tell apart.")
say(f"   {'slice':<32}{'n':>6}{'res':>5}{'P(res)':>8}{'pred':>7}{'AUC item':>9}{'AUC haz':>8}"
    f"{'AUC cure':>9}   95% CI")
for sname, key in SLICES.items():
    key = key.to_numpy()
    for level in pd.unique(key):
        m = np.flatnonzero(key == level)
        if o[m].sum() < 15:
            say(f"   {sname + ': ' + str(level):<32}{len(m):>6}{int(o[m].sum()):>5}   too few resolved")
            continue
        aucs = [time_auc(risk_pct[n][m], d[m], o[m], H, stratum[m])
                for n in ("item KM", "hazard", "mixture-cure")]
        boot = cluster_bootstrap(
            lambda ix, m=m: time_auc(risk_pct["mixture-cure"][m][ix], d[m][ix], o[m][ix], H, stratum[m][ix]),
            days[m], 500, rng)
        say(f"   {sname + ': ' + str(level):<32}{len(m):>6}{int(o[m].sum()):>5}"
            f"{1 - km_at(d[m], o[m], H):>8.3f}{1 - curves['mixture-cure'][m, H].mean():>7.3f}"
            + "".join(f"{a:>9.3f}" for a in aucs)
            + f"   [{np.nanpercentile(boot, 2.5):.3f}, {np.nanpercentile(boot, 97.5):.3f}]")
say()

# --- 6. what drives it: coefficients and permutation importance ---------------
say("6a. Coefficients per 1 sd of each feature, per fold (cure part: log-odds of ever resolving)")
say(f"    folds with a converged cure fit: {[k for k in FOLDS if converged[k]]}")
say(f"    {'feature':<20}" + "".join(f"{'cure f' + str(k):>9}" for k in FOLDS) + f"{'+/5':>5}"
    + "".join(f"{'haz f' + str(k):>8}" for k in FOLDS) + f"{'+/5':>5}")
for f in FEATURES:
    cp = [param(k, "cure_pi")[f] for k in FOLDS]
    hp = [param(k, "hazard")[f] for k in FOLDS]
    say(f"    {f:<20}" + "".join(f"{v:>+9.3f}" for v in cp) + f"{sum(v > 0 for v in cp):>5}"
        + "".join(f"{v:>+8.3f}" for v in hp) + f"{sum(v > 0 for v in hp):>5}")
say()

GROUPS = {f: [f] for f in FEATURES} | {
    "[all filing items]": [f for f in FEATURES if f.startswith("item_")] + ["n_items"],
    "[both run-ups]": ["runup_5d", "runup_20d"],
    "[liquidity+volume+vol]": ["log_dollar_volume", "abnormal_volume", "realised_vol_20d"],
}
N_PERM = 20


def fold_curves(raw, k, which):
    z = raw.assign(**((raw[FEATURES] - param(k, "scale_mu")[FEATURES]) / param(k, "scale_sd")[FEATURES]))
    if which == "mixture-cure":
        return cure_model.curves_from_params(z, FEATURES, H, param(k, "cure_pi"), param(k, "cure_timing"))
    return hazard_model.curves_from_params(z, FEATURES, H, param(k, "hazard"))


imp_rows = []
for k in FOLDS:
    m = fold == k
    raw = oos.loc[m].reset_index(drop=True)
    dk, ok, sk = d[m], o[m], stratum[m]
    for which in ("mixture-cure", "hazard"):
        base = curves[which][m]
        base_auc, base_ibs = time_auc(1 - base[:, H], dk, ok, H, sk), integrated_brier(base, dk, ok, sk)
        for gname, cols in GROUPS.items():
            aucs, ibss = [], []
            for _ in range(N_PERM):
                perm = raw.copy()
                perm[cols] = raw[cols].to_numpy()[rng.permutation(len(raw))]
                c = fold_curves(perm, k, which)
                aucs.append(time_auc(1 - c[:, H], dk, ok, H, sk))
                ibss.append(integrated_brier(c, dk, ok, sk))
            imp_rows.append({"fold": k, "model": which, "feature": gname,
                             "auc_drop": base_auc - np.mean(aucs), "ibs_rise": np.mean(ibss) - base_ibs})
imp = pd.DataFrame(imp_rows)
imp.to_parquet(OUT / "detection_importance.parquet")
say(f"6b. Permutation importance ({N_PERM} shuffles per fold, test rows only): drop in AUC 35 and")
say("    rise in IBS when a feature is shuffled. Correlated features share credit, so a group")
say("    can matter more than any of its members.")
for which in ("mixture-cure", "hazard"):
    g = imp[imp.model == which].groupby("feature").agg(
        auc=("auc_drop", "mean"), auc_sd=("auc_drop", "std"), pos=("auc_drop", lambda x: int((x > 0).sum())),
        ibs=("ibs_rise", "mean")).sort_values("auc", ascending=False)
    say(f"    {which}")
    for f, r in g.iterrows():
        say(f"      {f:<24}{r.auc:>+8.4f} (sd {r.auc_sd:.4f}, >0 in {r.pos}/5)   IBS {r.ibs:>+.6f}")
say()

# --- 7. the worst predictions, to read ------------------------------------------
pred = 1 - curves["mixture-cure"][:, H]
cols = ["fold", "ticker", "t0", "items", "duration_bars", "observed", "pred", "pct"]
table = oos.assign(pred=pred, pct=risk_pct["mixture-cure"])
missed = table[o].nsmallest(10, "pct")[cols]
fully_watched = ~o & (d == H)
false_alarm = table[fully_watched].nlargest(10, "pct")[cols]
pd.concat([missed.assign(kind="missed"), false_alarm.assign(kind="false alarm")]).to_parquet(
    OUT / "detection_worst.parquet")
say("7. Worst predictions (mixture-cure, P(resolve by bar 35), percentile within fold)")
say("   resolved, but ranked least likely to:")
for r in missed.itertuples():
    say(f"     {r.ticker:<6} {r.t0:%Y-%m-%d %H:%M}  items {r.items:<22} pred {r.pred:.3f} "
        f"(pct {r.pct:.2f})  resolved at bar {int(r.duration_bars)}")
say("   watched all 35 bars without resolving, but ranked most likely to:")
for r in false_alarm.itertuples():
    say(f"     {r.ticker:<6} {r.t0:%Y-%m-%d %H:%M}  items {r.items:<22} pred {r.pred:.3f} (pct {r.pct:.2f})")
say()

# --- figure --------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), facecolor=plots.SURFACE)
STYLE = {"item KM": dict(color=plots.MUTED, linestyle="--"), "hazard": dict(color=plots.ACCENT),
         "mixture-cure": dict(color=plots.SERIES)}
for name, st in STYLE.items():
    auc_t = [np.nanmean([time_auc(1 - curves[name][fold == k, t], d[fold == k], o[fold == k], t,
                                  stratum[fold == k]) for k in FOLDS]) for t in range(H + 1)]
    ax1.plot(range(H + 1), auc_t, linewidth=1.6, label=name, **st)
    tab = cal[(H, name)]
    ax2.plot(tab["predicted"], tab["observed"], marker="o", markersize=3.5, linewidth=1.3, label=name, **st)
plots.style_axes(ax1)
plots.style_axes(ax2)
ax1.axhline(0.5, color=plots.AXIS, linewidth=0.8)
for x in (7, 14, 21, 28):
    ax1.axvline(x - 0.5, color=plots.GRID, linewidth=0.6)
ax1.set_xlabel("bar after the filing (7 per session)", fontsize=7.5, color=plots.INK_2)
ax1.set_title("AUC(t): resolved by bar t vs not, mean of 5 folds", fontsize=8, color=plots.INK, loc="left")
lim = max(ax2.get_xlim()[1], ax2.get_ylim()[1])
ax2.plot([0, lim], [0, lim], color=plots.AXIS, linewidth=0.8)
ax2.set_xlabel("predicted P(resolves by bar 35), decile mean", fontsize=7.5, color=plots.INK_2)
ax2.set_ylabel("observed (1 - Kaplan-Meier)", fontsize=7.5, color=plots.INK_2)
ax2.set_title("Calibration at the horizon, pooled", fontsize=8, color=plots.INK, loc="left")
ax1.legend(frameon=False, fontsize=7, labelcolor=plots.INK_2)
fig.tight_layout()
fig.savefig(OUT / "detection_eval.png", dpi=200, facecolor=plots.SURFACE)
say("figure: data/interim/detection_eval.png")
say("done")
