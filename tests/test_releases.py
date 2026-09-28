from datetime import date

from event_latency.edgar.releases import plain_text, release_dates, released_before

# Wording taken from filings read in the Phase 5 detection audit.
FCF = ("Item 2.02 Results of Operations and Financial Condition On January 27, 2026, First "
       "Commonwealth Financial Corporation (the “Company”) issued a press release announcing "
       "financial results for the three and twelve month periods ended December 31, 2025.")
NVR = ("Item 2.02 Results of Operations and Financial Condition. On October 22, 2025, NVR, Inc. "
       "issued a press release reporting its financial results for the quarter ended "
       "September 30, 2025.")


def test_a_press_release_from_the_day_before_is_caught():
    assert release_dates(FCF) == [date(2026, 1, 27)]
    assert released_before(FCF, date(2026, 1, 28))


def test_a_same_day_release_is_not_stale_and_inc_does_not_end_the_sentence():
    assert release_dates(NVR) == [date(2025, 10, 22)]
    assert not released_before(NVR, date(2025, 10, 22))


def test_a_period_end_in_another_sentence_is_not_a_release_date():
    text = ("Results for the quarter ended December 31, 2025 were strong. A copy of the press "
            "release is furnished as Exhibit 99.1.")
    assert release_dates(text) == []


def test_issuing_shares_is_not_releasing_news():
    text = "On May 27, 2026, the Company issued 1,200,000 shares of its common stock."
    assert release_dates(text) == []
    assert not released_before(text, date(2026, 6, 1))


def test_other_phrasings_of_a_release_date():
    assert release_dates("a copy of the press release dated May 28, 2026") == [date(2026, 5, 28)]
    assert release_dates("as the Company publicly announced on Sept. 3, 2025,") == [date(2025, 9, 3)]


def test_the_latest_release_decides_and_future_dates_are_ignored():
    text = ("On January 27, 2026, the Company issued a press release announcing its results. "
            "On January 28, 2026, the Company announced a dividend. It announced on "
            "March 3, 2026 that it will hold a call.")
    assert not released_before(text, date(2026, 1, 28))


def test_a_conference_call_or_a_released_verb_is_a_public_release():
    """SBFG and WMK: no "press release" in the sentence, but the news was public."""
    call = ("On May 2, 2025, SB Financial Group, Inc. hosted a conference call and webcast to "
            "discuss its financial results for the first quarter ending March 31, 2025.")
    assert release_dates(call) == [date(2025, 5, 2)]
    assert released_before(call, date(2025, 5, 5))
    assert release_dates("On March 12, 2026, the Company released its earnings for the "
                         "fourth quarter.") == [date(2026, 3, 12)]


def test_an_old_announcement_being_updated_is_not_this_filings_release():
    """ABBV's July guidance update cites April's release; SJT's filing mistypes the
    year. An 8-K furnishes its release within four business days, so a date more
    than a week old is a reference, not the release being furnished."""
    abbv = "AbbVie updates the full-year guidance it announced on April 25, 2025."
    assert not released_before(abbv, date(2025, 7, 3))
    sjt = "On January 21, 2024, the San Juan Basin Royalty Trust issued a press release."
    assert not released_before(sjt, date(2025, 1, 21))
    cia = "On July 1, 2024, Citizens, Inc. (the “Company”) announced its new chief executive."
    assert released_before(cia, date(2024, 7, 8))          # a week old: still within reach


def test_plain_text_strips_markup_and_entities():
    assert plain_text("<p>On&#160;January&nbsp;27,&#160;2026</p><b>x</b>") == "On January 27, 2026 x"
