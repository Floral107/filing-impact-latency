"""Bulk-cache hourly bars for the listed universe.

    uv run python -m event_latency.prices.cache_hourly [limit]

Yahoo serves only the last 730 days of hourly data and refuses older ranges, so
this is an archiving job, not a warm-up: whatever is not captured now becomes
unreachable as the window slides. Re-running merges new bars into each cache
file rather than replacing it.

Resumable. A ticker whose cache file was written today is skipped, so an
interrupted run picks up where it stopped.
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import yaml

from event_latency.edgar.client import EdgarClient
from event_latency.edgar.events import listed_ciks
from event_latency.prices.intraday import hourly_bars

_MAX_CONSECUTIVE_FAILURES = 20   # ponytail: a run of UNEXPECTED errors means blocked


def _fresh_today(path: Path) -> bool:
    return path.exists() and date.fromtimestamp(path.stat().st_mtime) == date.today()


def main(limit: int | None = None) -> int:
    cfg = yaml.safe_load(Path("config/config.yaml").read_text())
    cache = Path(cfg.get("intraday", {}).get("cache_dir", "data/raw/intraday"))
    cache.mkdir(parents=True, exist_ok=True)

    client = EdgarClient(cfg["edgar"]["user_agent"], cfg["edgar"]["cache_dir"])
    tickers = sorted(listed_ciks(client).ticker.dropna().unique())[:limit]

    ok = skipped = failed = streak = 0
    started = time.monotonic()
    print(f"caching hourly bars for {len(tickers):,} tickers -> {cache}", flush=True)

    for i, ticker in enumerate(tickers, 1):
        if _fresh_today(cache / f"{ticker.upper()}.parquet"):
            skipped += 1
            continue
        try:
            hourly_bars(ticker, cache)
            ok += 1
            streak = 0
        except Exception as exc:
            failed += 1
            # "no hourly history" is a NORMAL outcome -- preferred shares,
            # warrants and units have none, and they cluster alphabetically, so
            # counting them toward the abort streak stops the run on a routine
            # block of BFS-PD-style tickers. Only unexpected errors mean blocked.
            if isinstance(exc, ValueError) and "no hourly history" in str(exc):
                streak = 0
            else:
                streak += 1
            if streak >= _MAX_CONSECUTIVE_FAILURES:
                print(f"ABORT after {streak} consecutive failures; last: "
                      f"{ticker} {type(exc).__name__}: {exc}", flush=True)
                break
        if i % 100 == 0:
            rate = i / (time.monotonic() - started)
            print(f"  {i:>5}/{len(tickers):,}  ok={ok} skip={skipped} fail={failed}"
                  f"  {rate:.1f}/s  eta {(len(tickers)-i)/rate/60:.0f}m", flush=True)

    print(f"done in {(time.monotonic()-started)/60:.1f}m: "
          f"{ok:,} cached, {skipped:,} skipped, {failed:,} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else None))
