"""Turn EDGAR submissions JSON into a tidy filing index.

Three properties of the raw data drive this module:

1. `filings.recent` holds at most ~1,000 filings. Older history lives in the
   separate files listed under `filings.files`, where the columnar block sits at
   the TOP level rather than nested under "filings". Ignoring those silently
   truncates a long-lived filer to recent years -- survivorship bias in a
   different costume.

2. `acceptanceDateTime` is UTC (trailing "Z"). This project is entirely about US
   market hours, so it is converted to America/New_York exactly once, here.
   Reading the string as ET would shift every event by 4-5 hours, and the shift
   would differ between summer and winter filings rather than being a constant
   offset anyone would notice.

3. Pre-modernisation filings carry a placeholder acceptance time of midnight ET.
   EDGAR only operates 06:00-22:00 ET, so midnight is never a real acceptance.
   `accepted_is_placeholder` marks them; they must not be used as t0.
"""

from __future__ import annotations

import pandas as pd

from event_latency.edgar.client import EdgarClient

ET = "America/New_York"
_BASE = "https://data.sec.gov/submissions/"
_KEEP = {
    "accessionNumber": "accession",
    "form": "form",
    "items": "items",
    "filingDate": "filing_date",
    "acceptanceDateTime": "accepted",
    "reportDate": "report_date",
    "primaryDocument": "primary_document",
}


def _block_to_frame(block: dict) -> pd.DataFrame:
    """One columnar block of parallel arrays -> rows."""
    return pd.DataFrame({new: block[old] for old, new in _KEEP.items()})


def filing_index(client: EdgarClient, cik: int) -> pd.DataFrame:
    """Every filing EDGAR holds for `cik`, including the older-history files."""
    data = client.submissions(cik)
    frames = [_block_to_frame(data["filings"]["recent"])]
    for older in data["filings"]["files"]:
        frames.append(_block_to_frame(client.get_json(_BASE + older["name"])))

    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "cik", cik)
    # format="ISO8601" throughout: without it pandas cannot infer a single format
    # across filers (some carry empty report dates) and silently falls back to
    # per-element dateutil parsing -- same answer, twice the time, and a warning.
    df["filing_date"] = pd.to_datetime(df["filing_date"], format="ISO8601")
    df["report_date"] = pd.to_datetime(
        df["report_date"], format="ISO8601", errors="coerce"
    )
    df["accepted"] = pd.to_datetime(
        df["accepted"], utc=True, format="ISO8601"
    ).dt.tz_convert(ET)
    df["accepted_is_placeholder"] = (
        df["accepted"].dt.hour.eq(0) & df["accepted"].dt.minute.eq(0)
    )
    return df.sort_values("accepted", ignore_index=True)


def item_codes(items: str) -> list[str]:
    """8-K `items` arrives as a comma-separated string, e.g. '2.02,9.01'."""
    return [code for code in (items or "").split(",") if code]
