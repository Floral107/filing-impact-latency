"""Read the worst detection predictions: the filing text, the press release, the prices."""
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from event_latency.edgar.client import EdgarClient
from event_latency.edgar.events import listed_ciks
from event_latency.edgar.filings import filing_index
from event_latency.prices.intraday import hourly_bars

cfg = yaml.safe_load(Path("config/config.yaml").read_text())
client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])
worst = pd.read_parquet("data/interim/detection_worst.parquet")
oos = pd.read_parquet("data/interim/detection_oos.parquet")
cik_of = listed_ciks(client).drop_duplicates("ticker").set_index("ticker")["cik"]
out = []


def document(text: str) -> None:
    if len(text) < 200 or "Request Rate Threshold" in text or "Undeclared Automated Tool" in text:
        raise ValueError("not a filing document")


def plain(doc: str) -> str:
    doc = re.sub(r"(?is)<(script|style).*?</\1>", " ", doc)
    doc = re.sub(r"(?s)<[^>]+>", " ", doc)
    return re.sub(r"\s+", " ", html.unescape(doc)).strip()


for r in worst.itertuples():
    row = oos[(oos.ticker == r.ticker) & (oos.t0 == r.t0)].iloc[0]
    out.append(f"=== {r.kind.upper()}: {r.ticker} {r.t0:%Y-%m-%d %H:%M} ({r.t0:%a})  items {r.items}")
    out.append(f"    pred {r.pred:.3f} (pct {r.pct:.2f}), duration {int(r.duration_bars)}, "
               f"observed {r.observed}; abnormal_volume {row.abnormal_volume:.2f}, "
               f"log$vol {row.log_dollar_volume:.1f}, vol20 {row.realised_vol_20d:.3f}")

    bars = hourly_bars(r.ticker, cfg["intraday"]["cache_dir"], refresh=False)
    pos0 = int(bars.index.searchsorted(r.t0))
    last = pos0 + max(int(r.duration_bars), 13) + 1
    window = bars.iloc[pos0 - 2: last + 1]
    ret = window["close"].pct_change(fill_method=None)
    big = ret.abs().idxmax()
    out.append(f"    closes from bar -2: " + " ".join(f"{c:.3g}" for c in window["close"]))
    out.append(f"    largest hourly move {ret[big]:+.1%} at {big:%m-%d %H:%M} "
               f"(bar {window.index.get_loc(big) - 2})")

    filings = filing_index(client, int(cik_of[r.ticker]))
    hit = filings[(filings.accepted == r.t0) & filings.form.str.startswith("8-K")]
    if hit.empty:
        out.append("    !! filing not found in the submissions index")
        continue
    acc = hit.iloc[0]["accession"].replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik_of[r.ticker])}/{acc}/"
    body = plain(client.fetch(base + hit.iloc[0]["primary_document"], document))
    items = [m for m in re.finditer(r"Item\s*(\d\.\d\d)", body, flags=re.I) if m.group(1) != "9.01"]
    start = items[0].start() if items else 0
    out.append(f"    8-K: {body[start:start + 700]}")

    names = [i["name"] for i in client.get_json(base + "index.json")["directory"]["item"]]
    ex99 = sorted(n for n in names if re.search(r"ex[-_]?99", n, re.I) and n.lower().endswith((".htm", ".html", ".txt")))
    if ex99:
        release = plain(client.fetch(base + ex99[0], document))
        out.append(f"    {ex99[0]}: {release[:500]}")
    out.append("")

Path("data/interim/detection_worst_read.txt").write_text("\n".join(out), encoding="utf-8")
print(f"read {len(worst)} events")
