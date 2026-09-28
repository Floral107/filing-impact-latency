"""When a filing's news reached the market, read from the filing's own words.

An 8-K's acceptance time is when the SEC took the document, not when its news
went out. A press release furnished with it has often crossed a newswire
already -- the evening before, or days before -- and the 8-K says so in
near-standard wording: "On January 27, 2026, the Company issued a press release
...". Of the ten most confident false alarms in the Phase 5 detection model,
four were in-session filings furnishing a press release from an earlier day. A
filing like that is not an in-session information event, whatever its
acceptance time says.

Only dates the text ties to a public disclosure are taken: "On <date>, ...
announced", "a press release dated <date>", "On <date>, ... hosted a conference
call". An 8-K is full of other dates -- the period a result covers, the day an
agreement was signed, the day notes were issued -- and none of them says when the
market heard the news.
"""

from __future__ import annotations

import html
import re
from datetime import date, timedelta

from event_latency.edgar.client import EdgarClient

_MONTH = (r"(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE = rf"({_MONTH})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})"
_RELEASE = r"(?i:press|news|earnings)\s+(?i:release)"
_ANNOUNCED = r"(?i:announced|reported|released|conference\s+call|webcast)"
# A furnished release reaches EDGAR within four business days of going out. A date
# older than a week is a reference to earlier news -- "the guidance it announced
# on April 25" in a July update -- not the release this filing furnishes.
_FURNISHING_WINDOW = timedelta(days=7)
# Within one sentence: a full stop followed by a capital ends it, so "NVR, Inc.
# issued a press release" stays whole while "... December 31, 2025. A copy of the
# press release" does not tie the period end to the release. Case-sensitive on
# purpose -- under IGNORECASE, [A-Z] would match "issued" too.
_SENTENCE = r"(?:(?!\.\s+[A-Z]).){0,250}?"
_PATTERNS = (
    re.compile(rf"\b(?i:on)\s+{_DATE},?\s{_SENTENCE}\b(?:{_RELEASE}|{_ANNOUNCED})\b"),
    re.compile(rf"\b{_RELEASE}\s+(?i:dated|issued\s+on|on)\s+{_DATE}"),
    re.compile(rf"\b(?i:announced|reported|released)\s+(?i:on)\s+{_DATE}"),
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def plain_text(document: str) -> str:
    """An HTML or text filing document as one line of plain text."""
    document = re.sub(r"(?is)<(script|style).*?</\1>", " ", document)
    document = re.sub(r"(?s)<[^>]+>", " ", document)
    return re.sub(r"\s+", " ", html.unescape(document)).strip()


def release_dates(text: str) -> list[date]:
    """Every date the text ties to a public release of news."""
    found = []
    for pattern in _PATTERNS:
        for m in pattern.finditer(text):
            try:
                found.append(date(int(m.group(3)), _MONTHS.index(m.group(1)[:3].lower()) + 1,
                                  int(m.group(2))))
            except ValueError:               # "February 30": a typo, not a date
                continue
    return found


def released_before(text: str, day: date) -> bool:
    """Did the filing's news go out on a day before `day`?

    The latest release date in the week up to `day` decides: an 8-K furnishing
    yesterday's results and today's guidance carries news of its own. Dates after
    `day` -- next week's conference call -- say nothing about the past, dates more
    than a week before it are references to older news, and a filing that names
    no release date is given the benefit of the doubt.
    """
    dates = [d for d in release_dates(text) if day - _FURNISHING_WINDOW <= d <= day]
    return bool(dates) and max(dates) < day


def _document(body: str) -> None:
    if len(body) < 200 or "Request Rate Threshold" in body or "Undeclared Automated Tool" in body:
        raise ValueError("EDGAR returned an error page, not the filing")


def filing_text(client: EdgarClient, cik: int, accession: str, document: str) -> str:
    """A filing's primary document -- the 8-K itself, not its exhibits -- as plain text."""
    if not document:                      # no primary document listed: nothing to read
        return ""
    folder = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{document}"
    return plain_text(client.fetch(url, _document))
