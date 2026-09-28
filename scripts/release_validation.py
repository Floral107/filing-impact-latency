"""Validate the release-date rule on every event in the current dataset (and warm the cache).

Coverage, stale share by item and hour, agreement with EDGAR's own cover-page date
on pure earnings filings, and samples of the matched sentences to read.
"""
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml

from event_latency.dataset import primary_item
from event_latency.edgar.client import EdgarClient
from event_latency.edgar.events import events_for_cik, listed_ciks
from event_latency.edgar.filings import item_codes
from event_latency.edgar.releases import _PATTERNS, filing_text, release_dates, released_before

cfg = yaml.safe_load(Path("config/config.yaml").read_text())
client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])
df = pd.read_parquet("data/processed/events_in_session.parquet")
cik_of = listed_ciks(client).drop_duplicates("ticker").set_index("ticker")["cik"]
LOG = Path("data/interim/release_validation.txt")
rows, failed = [], {}

for n, (ticker, group) in enumerate(df.groupby("ticker"), 1):
    cik = int(cik_of[ticker])
    ev = events_for_cik(client, cik, item=None, start=cfg["label"]["start"])
    for r in group.itertuples():
        f = ev[ev.t0 == r.t0].iloc[0]
        try:
            text = filing_text(client, cik, f.accession, f.primary_document)
        except (httpx.HTTPError, ValueError) as exc:     # retried from cache on the next run
            failed[type(exc).__name__] = failed.get(type(exc).__name__, 0) + 1
            continue
        day = r.t0.date()
        dates = [d for d in release_dates(text) if d <= day]
        snippet = ""
        for pattern in _PATTERNS:
            m = pattern.search(text)
            if m:
                snippet = m.group(0)[:220]
                break
        rows.append({"ticker": ticker, "t0": r.t0, "items": r.items, "item": primary_item(r.items),
                     "hour": r.hour_of_day, "observed": r.observed, "found": bool(dates),
                     "latest": max(dates) if dates else None, "stale": released_before(text, day),
                     "report_date": f.report_date, "snippet": snippet})
    if n % 200 == 0:
        LOG.write_text(f"{n} tickers, {len(rows)} events read, failed {failed}\n", encoding="utf-8")

out = pd.DataFrame(rows)
out.to_parquet("data/interim/release_validation.parquet")
lines = [f"{len(out):,} of {len(df):,} events read; failed fetches: {failed or 'none'}", ""]
top = out["item"].where(out["item"].isin(["2.02", "7.01", "8.01", "5.02", "1.01"]), "other")
tab = out.groupby(top).agg(n=("found", "size"), release_date_found=("found", "mean"),
                           stale=("stale", "mean"))
lines += ["by primary item:", tab.to_string(float_format="{:.1%}".format), ""]
first_hour = out["hour"] < 10.5
lines += [f"stale: first hour {out[first_hour].stale.mean():.1%} (n={first_hour.sum()}), "
          f"later {out[~first_hour].stale.mean():.1%} (n={(~first_hour).sum()})",
          f"stale overall {out.stale.mean():.1%} ({int(out.stale.sum())} events, "
          f"{int(out[out.stale].observed.sum())} of them resolved; resolve rate stale "
          f"{out[out.stale].observed.mean():.1%} vs kept {out[~out.stale].observed.mean():.1%})", ""]

pure = out["items"].map(lambda s: set(item_codes(s)) <= {"2.02", "9.01"})
p = out[pure].copy()
p["cover_earlier"] = pd.to_datetime(p["report_date"]).dt.date < p["t0"].map(lambda t: t.date())
lines += ["pure earnings filings (items 2.02/9.01 only): the cover-page date of the earliest",
          "event IS the public announcement date, so it is an independent check",
          pd.crosstab(p["stale"], p["cover_earlier"], rownames=["text says stale"],
                      colnames=["cover date earlier"]).to_string(), ""]

rng = np.random.default_rng(0)
def sample(frame, k, title):
    lines.append(title)
    for r in frame.sample(min(k, len(frame)), random_state=1).itertuples():
        lines.append(f"  {r.ticker:<6} {r.t0:%Y-%m-%d %H:%M} items {r.items:<18} latest {r.latest} "
                     f"cover {pd.Timestamp(r.report_date).date() if pd.notna(r.report_date) else None}")
        lines.append(f"      {r.snippet}")
    lines.append("")

sample(out[out.stale], 20, "STALE, random 20 -- is the date really the release date?")
sample(p[~p.stale & p.cover_earlier], 12, "PURE EARNINGS, cover date earlier but text not stale -- misses?")
sample(p[p.stale & ~p.cover_earlier], 12, "PURE EARNINGS, text stale but cover date not earlier -- false alarms?")
sample(out[~out.found & out.item.isin(["2.02", "7.01"])], 10, "2.02/7.01 WITH NO RELEASE DATE FOUND")
LOG.write_text("\n".join(lines), encoding="utf-8")
print("done")
