import pytest

from event_latency.edgar.index import form_index

IDX = "\n".join([
    "Description:           Master Index of EDGAR Dissemination Feed",
    "",
    "CIK|Company Name|Form Type|Date Filed|Filename",
    "-" * 80,
    "1063250|DEAD COMPANY INC|8-K|2005-02-16|edgar/data/1063250/x.txt",
    "1318808|LIVE COMPANY CORP|8-K|2005-02-22|edgar/data/1318808/y.txt",
    "1322448|SOMEONE ELSE LTD|10-K|2005-03-29|edgar/data/1322448/z.txt",
    "",
])


class FakeClient:
    def __init__(self, text=IDX):
        self.text = text

    def fetch(self, url, validate):
        validate(self.text)
        return self.text


def test_parses_rows_and_filters_by_form():
    df = form_index(FakeClient(), 2005, 1, form="8-K")
    assert list(df.cik) == [1063250, 1318808]
    assert df.company.tolist() == ["DEAD COMPANY INC", "LIVE COMPANY CORP"]
    assert str(df.date_filed.iloc[0].date()) == "2005-02-16"


def test_unfiltered_index_keeps_every_form():
    assert len(form_index(FakeClient(), 2005, 1)) == 3


def test_an_error_page_is_rejected_rather_than_parsed():
    with pytest.raises(ValueError, match="not an EDGAR master index"):
        form_index(FakeClient("<html>Undeclared Automated Tool</html>"), 2005, 1)


def test_a_malformed_row_fails_loudly_instead_of_vanishing():
    broken = IDX.replace("1322448|SOMEONE ELSE LTD|10-K|2005-03-29|edgar/data/1322448/z.txt",
                         "1322448|MISSING FIELDS LTD|10-K")
    with pytest.raises(ValueError, match="malformed rows"):
        form_index(FakeClient(broken), 2005, 1)
