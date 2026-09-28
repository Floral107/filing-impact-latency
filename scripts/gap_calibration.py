"""Does the overnight-gap check separate first-hour filings from placebo mornings?

Mirrors the clock audit's opening-bar result (|z| > 2: earnings 28.5% vs placebo
4.0%). Placebo: 09:45 on a random morning of the same stock, clear of any 8-K
from two sessions before its first bar to the end of its window.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from event_latency.dataset import SESSION_OPEN, event_model, overnight_gap_z, primary_item, session_gaps
from event_latency.edgar.client import EdgarClient
from event_latency.edgar.events import events_for_cik, first_reactable_bar, listed_ciks
from event_latency.prices.intraday import hourly_bars

cfg = yaml.safe_load(Path("config/config.yaml").read_text())
lab, cache = cfg["label"], Path(cfg["intraday"]["cache_dir"])
H, EST, GAP = lab["horizon_bars"], lab["est_sessions"], lab["gap_sessions"]
client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])
rng = np.random.default_rng(0)
events = pd.read_parquet("data/processed/events_in_session.parquet")
first = events[events["hour_of_day"] < 10.5]
spy = hourly_bars("SPY", cache, refresh=False)
mret, mgaps = spy.close.pct_change(fill_method=None).dropna(), session_gaps(spy)
cik_of = listed_ciks(client).drop_duplicates("ticker").set_index("ticker")["cik"]
real, plac, skipped = [], [], {}

for ticker, group in first.groupby("ticker"):
    hourly = hourly_bars(ticker, cache, refresh=False)
    bars = hourly.index
    blocked = np.zeros(len(bars), dtype=bool)
    for t in events_for_cik(client, int(cik_of[ticker]), item=None, start=lab["start"])["t0"]:
        a = first_reactable_bar(bars, t)
        if a is not None:
            j = bars.get_loc(a)
            blocked[max(0, j - 14): j + H + 1] = True
    mornings = np.flatnonzero((bars.time == SESSION_OPEN) & ~blocked)
    for ev in group.itertuples():
        try:
            m = event_model(hourly, mret, ev.t0, H, EST, GAP)
        except ValueError:
            m = None
        if m is None or bars[bars.searchsorted(ev.t0.normalize())].time() != SESSION_OPEN:
            skipped["real: no model or no 09:30 bar"] = skipped.get("real: no model or no 09:30 bar", 0) + 1
            continue
        real.append({"ticker": ticker, "t0": ev.t0, "item": primary_item(ev.items),
                     "observed": ev.observed, "z": overnight_gap_z(hourly, mgaps, m)})
        for _ in range(5):
            if not len(mornings):
                break
            t_p = bars[int(rng.choice(mornings))] + pd.Timedelta(15, "min")
            try:
                mp = event_model(hourly, mret, t_p, H, EST, GAP)
            except ValueError:
                continue
            if mp is not None:
                plac.append({"z": overnight_gap_z(hourly, mgaps, mp)})
                break

real, plac = pd.DataFrame(real), pd.DataFrame(plac)
real.to_parquet("data/interim/gap_calibration_real.parquet")
out = [f"first-hour events {len(real):,} (skipped {skipped}), placebo mornings {len(plac):,}", ""]
trip = lambda z: (z.abs() > 2).mean()
out.append(f"placebo           |z| mean {plac.z.abs().mean():.2f}   |z|>2 {trip(plac.z):.1%}   "
           f"|z|>2.5 {(plac.z.abs() > 2.5).mean():.1%}   |z|>3 {(plac.z.abs() > 3).mean():.1%}")
for name, part in [("all first-hour", real), ("2.02 earnings", real[real.item == "2.02"]),
                   ("all but 2.02", real[real.item != "2.02"])]:
    out.append(f"{name:<18}|z| mean {part.z.abs().mean():.2f}   |z|>2 {trip(part.z):.1%}   "
               f"n={len(part)}   resolved among |z|>2: {part[part.z.abs() > 2].observed.mean():.1%} "
               f"vs {part[part.z.abs() <= 2].observed.mean():.1%} otherwise")
out += ["", "for comparison, the opening-bar check on filings after 10:30 (clock audit):",
        "  all 13.4% vs placebo 4.4%; 2.02 earnings 28.5% vs 4.0%"]
Path("data/interim/gap_calibration.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
