"""Enumerate filings from EDGAR's quarterly full-index files.

Why this exists alongside the submissions API -- the two answer different
questions, and only one of them is survivorship-free:

    submissions/CIK##########.json
        everything ONE filer ever filed. Rich: item codes, acceptance times.
        But you must already know the CIK, and its `tickers` field reflects
        TODAY, so a delisted company's ticker is simply gone.

    full-index/{year}/QTR{q}/master.idx
        everything EVERY filer filed in that quarter, including companies that
        have since gone bankrupt, been acquired, or delisted. A historical
        record, not a snapshot.

The index is therefore the discovery source for a historical event universe;
it carries no item codes and no acceptance time, so the submissions API fills
in the metadata afterwards.

master.idx is used rather than the sibling form.idx: same rows, but pipe
delimited. form.idx is fixed-width and its header row is NOT aligned with its
data rows, so any offset read off the header silently mis-slices every field.
"""

from __future__ import annotations

import pandas as pd

from event_latency.edgar.client import EdgarClient

_HEADER = "CIK|Company Name|Form Type|Date Filed|Filename"
_NAMES = ["cik", "company", "form", "date_filed", "file_name"]


def _require_index_header(text: str) -> None:
    if _HEADER not in text[:5000]:
        raise ValueError("response is not an EDGAR master index (no header row)")


def form_index(
    client: EdgarClient, year: int, quarter: int, form: str | None = None
) -> pd.DataFrame:
    """Every filing in one quarter, optionally filtered to a single form type."""
    url = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.idx"
    lines = client.fetch(url, _require_index_header).splitlines()

    start = next(i for i, line in enumerate(lines) if line.startswith(_HEADER)) + 2
    rows = [line.split("|") for line in lines[start:] if line.strip()]

    malformed = [r for r in rows if len(r) != len(_NAMES)]
    if malformed:  # surface it rather than silently dropping rows
        raise ValueError(f"{len(malformed)} malformed rows in {url}: {malformed[0]!r}")

    df = pd.DataFrame(rows, columns=_NAMES)
    if form is not None:
        df = df[df.form == form]
    df = df.astype({"cik": int})
    df["date_filed"] = pd.to_datetime(df["date_filed"])
    return df.reset_index(drop=True)
