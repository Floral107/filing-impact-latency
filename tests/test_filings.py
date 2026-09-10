import pandas as pd

from event_latency.edgar.filings import filing_index, item_codes

RECENT = {
    "accessionNumber": ["a1", "a2"],
    "form": ["8-K", "8-K"],
    "items": ["2.02,9.01", "5.02"],
    "filingDate": ["2026-07-30", "2026-01-29"],
    # same 16:30 ET moment, four hours apart in UTC because of DST
    "acceptanceDateTime": ["2026-07-30T20:30:28.000Z", "2026-01-29T21:30:33.000Z"],
    "reportDate": ["2026-07-30", "2026-01-29"],
    "primaryDocument": ["d1.htm", "d2.htm"],
}
OLD = {
    "accessionNumber": ["a0"],
    "form": ["10-K"],
    "items": [""],
    "filingDate": ["1994-01-26"],
    "acceptanceDateTime": ["1994-01-26T05:00:00.000Z"],  # midnight ET placeholder
    "reportDate": [""],
    "primaryDocument": ["d0.txt"],
}


class FakeClient:
    def submissions(self, cik):
        return {"filings": {"recent": RECENT, "files": [{"name": "older.json"}]}}

    def get_json(self, url):
        assert url.endswith("older.json")
        return OLD


def test_dst_is_handled_so_both_filings_land_at_1630_et():
    df = filing_index(FakeClient(), 320193)
    accepted = df.set_index("accession")["accepted"]
    assert accepted["a1"].strftime("%H:%M") == "16:30"
    assert accepted["a2"].strftime("%H:%M") == "16:30"


def test_older_history_file_is_followed():
    df = filing_index(FakeClient(), 320193)
    assert list(df["accession"]) == ["a0", "a2", "a1"]  # sorted by acceptance


def test_placeholder_midnight_timestamps_are_flagged():
    df = filing_index(FakeClient(), 320193)
    flagged = df.set_index("accession")["accepted_is_placeholder"]
    assert flagged["a0"] and not flagged["a1"] and not flagged["a2"]


def test_item_codes_splits_the_comma_string():
    assert item_codes("2.02,9.01") == ["2.02", "9.01"]
    assert item_codes("") == []
