"""Phase 2's deconvolution, redone on the final cleaned sample.

    observed = p * signal + (1 - p) * null

Two changes from the Phase 2 run, both forced by what came after it:
  * placebos are MATCHED -- same stock, same bar of the day, same minute offset of
    t0 before its first bar, clear of every 8-K, and put through the same
    moved-before-t0 check as real events -- so the null is the cleaned population's
    null, not a pooled one;
  * real events cut off early by a later filing count for the bars they were
    watched: the observed exit distribution is 1 - Kaplan-Meier, not raw counts.
    The mixture identity holds for cumulative incidence, so the bin masses feed the
    same `deconvolve`.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from event_latency.dataset import event_model, event_segment, in_session, opening_bar_moved, session_gaps
from event_latency.edgar.client import EdgarClient
from event_latency.edgar.events import events_for_cik, first_reactable_bar, listed_ciks
from event_latency.labels.deconvolve import deconvolve, signal_fraction
from event_latency.labels.latency import label_path, normalised_path
from event_latency.models.baselines import km_on_grid
from event_latency.prices.intraday import hourly_bars, slot_of_day

cfg = yaml.safe_load(Path("config/config.yaml").read_text())
lab, cache = cfg["label"], Path(cfg["intraday"]["cache_dir"])
K, H, EST, GAP, QZ = lab["k"], lab["horizon_bars"], lab["est_sessions"], lab["gap_sessions"], lab["quiet_open_z"]
client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])
rng = np.random.default_rng(7)
BINS = [(0, 0), (1, 2), (3, 6), (7, 13), (14, H)]
NAMES = ["bar 0", "bars 1-2", "bars 3-6", "bars 7-13", "bars 14+"]

events = pd.read_parquet("data/processed/events_in_session.parquet")
spy = hourly_bars("SPY", cache, refresh=False)
mret, mgaps = spy.close.pct_change(fill_method=None).dropna(), session_gaps(spy)
cik_of = listed_ciks(client).drop_duplicates("ticker").set_index("ticker")["cik"]
plac, redrawn = [], 0

for ticker, group in events.groupby("ticker"):
    hourly = hourly_bars(ticker, cache, refresh=False)
    bars = hourly.index
    slots = slot_of_day(bars).to_numpy()
    blocked = np.zeros(len(bars), dtype=bool)
    for t in events_for_cik(client, int(cik_of[ticker]), item=None, start=lab["start"])["t0"]:
        a = first_reactable_bar(bars, t)
        if a is not None:
            j = bars.get_loc(a)
            blocked[max(0, j - 14): j + H + 1] = True
    for ev in group.itertuples():
        a = first_reactable_bar(bars, ev.t0)
        offset, slot = a - ev.t0, slots[bars.get_loc(a)]
        pool = np.flatnonzero((slots == slot) & ~blocked)
        pool = pool[(pool >= 14) & (pool < len(bars) - H - 1)]
        for _ in range(8):
            if not len(pool):
                break
            t_p = bars[int(rng.choice(pool))] - offset
            if not in_session(t_p):
                continue
            try:
                m = event_model(hourly, mret, t_p, H, EST, GAP)
            except ValueError:
                continue
            if m is None:
                continue
            if opening_bar_moved(hourly, m, t_p, QZ, mgaps):
                redrawn += 1                 # the same check real events had to pass
                continue
            dur, obs = label_path(normalised_path(*event_segment(hourly, m, H)), K, H)
            plac.append({"first_hour": ev.hour_of_day < 10.5, "dur": dur, "obs": obs})
            break

plac = pd.DataFrame(plac)
plac.to_parquet("data/interim/deconv_final_placebo.parquet")
days = events["t0"].dt.tz_convert("America/New_York").dt.normalize().to_numpy()


def masses(d, o, pd_, po):
    """(observed bin masses from 1 - KM, null bin masses from placebo counts)."""
    f_obs = 1.0 - km_on_grid(d, o, H)
    obs = np.array([f_obs[hi] - (f_obs[lo - 1] if lo else 0.0) for lo, hi in BINS])
    null = np.array([np.mean(po & (pd_ >= lo) & (pd_ <= hi)) for lo, hi in BINS])
    return obs, null


def run(ev, pl, title):
    d, o = ev["duration_bars"].to_numpy(int), ev["observed"].to_numpy(bool)
    pd_, po = pl["dur"].to_numpy(int), pl["obs"].to_numpy(bool)
    obs, null = masses(d, o, pd_, po)
    R, F = obs.sum(), null.sum()
    p = signal_fraction(R, F)
    sig, neg = deconvolve(obs, null, p)
    ev_days = days[ev.index.to_numpy()]
    groups = [np.flatnonzero(ev_days == u) for u in np.unique(ev_days)]
    boot = []
    for _ in range(2000):
        bi = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        bp = rng.integers(0, len(pd_), len(pd_))
        ob, nb = masses(d[bi], o[bi], pd_[bp], po[bp])
        pb = signal_fraction(ob.sum(), nb.sum()) if ob.sum() > 0 else 0.0
        if pb > 0:
            boot.append(deconvolve(ob, nb, pb)[0])
    lo_ci, hi_ci = np.percentile(np.vstack(boot), [5, 95], axis=0)
    results.append(pd.DataFrame({"group": title, "bin": NAMES, "observed": obs / R, "null": null / F,
                                 "signal": sig, "lo": lo_ci, "hi": hi_ci, "R": R, "F": F, "p": p,
                                 "n_events": len(ev), "n_placebo": len(pl)}))
    out = [f"{title}: {len(ev):,} events, {len(pl):,} matched placebos",
           f"  exit rate by bar 35: real R = {R:.1%} (1 - Kaplan-Meier), null F = {F:.1%} "
           f"-> p = {p:.1%} of exits are signal; clipped negative mass {neg:.3f}",
           f"  {'bin':<11}{'observed':>10}{'null':>8}{'SIGNAL':>9}   90% CI (days resampled)"]
    for i, name in enumerate(NAMES):
        out.append(f"  {name:<11}{obs[i] / R:>10.1%}{null[i] / F:>8.1%}{sig[i]:>9.1%}"
                   f"   [{lo_ci[i]:.1%}, {hi_ci[i]:.1%}]")
    # Sensitivity. p = (R - F) / R assumes real events' noise exits as often as
    # placebo windows do. If the late bin -- where noise dominates -- is taken to
    # hold no signal at all, p is pinned by it instead.
    p_late = 1.0 - (obs[-1] / R) / (null[-1] / F)
    if 0 < p_late <= 1:
        sig_late, neg_late = deconvolve(obs, null, p_late)
        out.append(f"  sensitivity, p pinned so the late bin holds no signal: p = {p_late:.1%}; signal "
                   + ", ".join(f"{n} {s:.1%}" for n, s in zip(NAMES, sig_late))
                   + f"; clipped {neg_late:.3f}")
    return out


results: list[pd.DataFrame] = []
lines = [f"placebo draws redrawn because they tripped the moved-before-t0 check: {redrawn:,}", ""]
fh = events["hour_of_day"] < 10.5
lines += run(events, plac, "ALL in-session events") + [""]
lines += run(events[~fh], plac[~plac.first_hour], "filed after 10:30") + [""]
lines += run(events[fh], plac[plac.first_hour], "filed 09:30-10:30") + [""]
d_all, o_all = events["duration_bars"].to_numpy(int), events["observed"].to_numpy(bool)
watched = ~(~o_all & (d_all < H))
lines += ["late exits (bars 14-35) as a share of windows -- is the misfit a censoring artifact?",
          f"  real, Kaplan-Meier            {np.diff(1.0 - km_on_grid(d_all, o_all, H))[13:].sum():.2%}",
          f"  real, watched all 35 bars     {(o_all & (d_all >= 14))[watched].mean():.2%}"
          f"  (n={watched.sum():,})",
          f"  placebo windows               {(plac.obs & (plac.dur >= 14)).mean():.2%}", ""]
lines += ["Phase 2 (before any cleaning, pooled random placebos): bar 0 57.0%, bars 1-2 21.5%,",
          "bars 3-6 13.3%, bars 7-13 8.2%, bars 14+ 0.0%; p = 55.8%"]
Path("data/interim/deconv_final.txt").write_text("\n".join(lines), encoding="utf-8")
pd.concat(results, ignore_index=True).to_parquet("data/interim/deconv_final.parquet")
print("\n".join(lines))
