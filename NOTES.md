# NOTES — running decision log

Every decision, its reasoning, and what was rejected. Newest phase last.

---

## Phase 0 — Specification (2026-09-10)

Locked decisions live in [SPEC.md](SPEC.md); theory background in [ELMELET.md](ELMELET.md).
What was **rejected** and why:

- **Relative latency threshold `p·|CAR_H|`** — rejected. It can never censor
  (`|CAR(0,H)| ≥ 0.5|CAR_H|` is trivially true), so the entire survival-analysis
  design would have had nothing to do. Worse, conditioning on large `|CAR_H|` makes
  the path a Brownian bridge, whose expectation `(t/H)·a` crosses the threshold
  mid-window — so pure-noise events get a *median latency* label. A model could
  score well while only learning signal-to-noise ratio. Replaced with an absolute
  band `k·σᵢ(τ)` with `k` calibrated by null simulation.
- **Peak |CAR| as the impact measure** — rejected. Upward-biased by construction,
  grows like σ√H even at zero true impact. Measures how long we looked.
- **Time-to-peak as a secondary label** — demoted to diagnostic only. Under a
  driftless walk the argmax is arcsine-distributed (U-shaped, mass at both ends),
  which makes it a bad label but a free null detector.
- **Two-stage classifier + conditional latency model** — deferred, not adopted.
  With an absolute threshold, "no impact" and "right-censored" are the same set,
  so one survival model covers both. Returns only if the Kaplan–Meier curve
  plateaus well above zero (a real cure fraction).
- **Yahoo Finance as the second event source** — rejected. `yfinance`'s `.news`
  returns only recent articles; no historical archive means nothing to backtest on.
  Slot reserved for S&P Global instead.
- **H = 60 days** (the classic PEAD window) — rejected for v0. Noise grows σ√H
  while impact does not; at σ≈2%/day the noise floor at H=60 is ~15.5%, larger
  than a typical 8-K's move. H=20 (~8.9%) keeps the signal above the floor.

---

## Phase 1 — Data acquisition

### Step 1 — EDGAR client (commit 6b08c6f)

Polite cached client. 10 req/s ceiling, contact User-Agent, disk cache mirroring
the URL path so it doubles as the resume mechanism and the reproducibility record.

**Root-caused during the step:** the client originally wrote the response body to
cache *before* parsing it. SEC serves an HTML "Undeclared Automated Tool" page with
a normal status code, so `raise_for_status()` passes and the bad page would land in
cache permanently. Now parses first, writes only what parsed. Regression test added.

### Step 2 — Timestamp mechanics

Empirical, on 11,884 filings from a 15-filer spread (1995–2026). Findings:

**1. `acceptanceDateTime` is UTC, not ET.** `2026-07-30T20:30Z` and
`2026-01-29T21:30Z` are *both* 16:30 ET. Reading the string as ET would shift every
event 4–5 hours, and the shift differs summer vs winter — not even a constant offset
anyone would spot. Converted once in `filings.py`; DST test asserts both land at 16:30.

**2. Timestamps before 2003 are fake.** Pre-modernisation records carry a
placeholder acceptance of midnight ET. Placeholder rate: 100% through 2001, 28% in
2002, **0% from 2003**. EDGAR only operates 06:00–22:00 ET, so midnight is never
real. → **Study period starts 2003-01-01.** Flagged per-row as
`accepted_is_placeholder`.

**3. The 17:30 ET cutoff is real, and the Form 3/4/5 exemption is real.**

| | accepted ≤17:30 | accepted >17:30 |
|---|---|---|
| Forms 3/4/5 (exempt) | 99.9% same-day | 99.9% same-day |
| all other forms | 97.8% same-day | **29.9% same-day** |

The 29.9% is not a contradiction: the SEC rule keys on when transmission *begins*,
while `acceptanceDateTime` records when acceptance *completed*. A filing started at
17:29 and accepted at 17:45 keeps the same-day date.

**4. Most events happen when the market is closed** — and this materially reduces
the press-release risk from Phase 0.

| | all 8-K (n=1638) | Item 2.02 (n=403) |
|---|---|---|
| pre-market <09:30 | 17.6% | 18.9% |
| in session 09:30–16:00 | 19.3% | **8.7%** |
| after close 16:00–17:30 | 58.4% | **70.5%** |
| late >17:30 | 4.7% | 2.0% |

Median 2.02 acceptance: **16:22 ET**, 22 minutes after the close.

> **Corrected in step 5.** This table came from 15 filers skewed micro-cap by the
> sampling method, and I flagged it at the time as needing a re-check. It did. On
> 3,115 events from 150 random listed CIKs the *outside-session* total holds
> (85.4% vs 89.4%) but the split between the two modes is quite different:
> pre-market is **39.8%**, not 18.9%, and after-close **45.6%**, not 70.5%. The
> corrected figures are in step 5 and are the ones that matter, because the
> pre/post-close mix is what drives the day-0 mapping.

**Consequence.** 89.4% of earnings 8-Ks land outside the trading session, so the
first tradeable moment is the next session's open. Event day 0 must be defined as
*the first trading session beginning after t0* — not the calendar day of t0.

**This downgrades the Phase 0 press-release worry for v0.** If the wire release goes
out at 16:05 and the 8-K is accepted at 16:22, both are after the close and day 0 is
identical — the gap is invisible at daily resolution. It only bites when the release
and the filing straddle a session boundary (roughly the 8.7% in-session cases), or at
v1 intraday resolution. EX-99.1 timestamp parsing is therefore a **v1** task, not a
v0 blocker.

### Step 3 — Survivorship-free event enumeration

**Rejected mid-step: `form.idx`.** It is fixed-width, and its header row is *not*
aligned with its data rows (`Company Name` at offset 12 in the header, 17 in the
data). Deriving offsets from the header silently mis-slices every field. Rather
than hardcode brittle per-year widths, switched to the sibling **`master.idx`** —
identical rows, pipe-delimited. Simplification, not a fix on top of a fix.

**The survivorship measurement.** Distinct CIKs filing 8-Ks per year, checked
against today's `company_tickers.json` (8,013 CIKs):

| year | 8-K filers | still listed | vanished | gap |
|---|---|---|---|---|
| 2005 | 13,452 | 1,898 | 11,554 | **85.9%** |
| 2010 | 9,130 | 2,325 | 6,805 | 74.5% |
| 2015 | 7,826 | 2,893 | 4,933 | 63.0% |
| 2020 | 7,012 | 3,766 | 3,246 | 46.3% |

In events rather than companies: of 116,283 8-K filings in 2005, only 22,729 come
from companies still listed today — **80.5% of the events would have silently
disappeared** had we built the universe from the ticker file.

**Caveat — this is an upper bound.** The 8-K filer count includes trusts, SPVs,
ABS issuers and shells that were never listed equities and were never in scope.
The true gap for listed operating companies is smaller, and measuring it requires
a point-in-time listed-equity universe, which is precisely what EDGAR does not give
us. Treat 85.9% as "the naive approach is badly wrong", not as the exact figure.

**Direction of the bias.** Firms that vanish are disproportionately small,
distressed and thinly covered — which by Hong, Lim & Stein (2000) are exactly the
firms whose information diffuses *slowest*. Survivorship therefore removes the
long-latency events preferentially: it **biases latency estimates downward** and
understates their variance. The market would look faster and more uniform than it is.

**Mitigation and what stays broken.** Enumeration is fixed: `master.idx` is a
historical record and includes the dead. What is not fixed is *prices* — a delisted
company has no ticker in `submissions.tickers`, so we cannot fetch its bars.
Whether the gap can actually be closed depends on S&P Global's security master
carrying historical identifiers and delisted price history. Deferred to the price
step, and recorded in SPEC.md as an open item rather than a solved one.

**CIK→ticker failure mode, quantified.** `company_tickers.json` holds 10,407 ticker
entries across 8,013 distinct CIKs — ~2,400 CIKs carry more than one ticker (dual
share classes). The mapping is one-to-many in both directions over time, so it can
never be a dict lookup.

### Step 4 — Prices

**Alpaca dropped for v0.** Two documented facts, both checked against Alpaca's own
docs rather than assumed: historical data starts in **2016 on every plan** ("Since
2016" for Basic *and* Algo Trader Plus), and the free tier's historical bars come
from the `iex` feed — the only one "usable without subscription" — covering ~2.5%
of US volume. A daily close built from IEX trades is not the official
closing-auction price, and the gap is worst in the mid-cap band we target.
Switched to yfinance for v0 daily; Alpaca stays earmarked for v1 intraday.

Note this is not a reversal of the Phase 0 rejection of Yahoo. That was about
`.news` having no historical archive. Price history is a different product and
goes back decades (AAPL: 11,527 bars from 1980).

**A test of mine that did not test anything.** The first split check compared
`auto_adjust=False` against `auto_adjust=True` and found no difference — which I
briefly read as "adjustment works". It does not: yfinance splits-adjusts
*always*, and `auto_adjust` toggles only the *dividend* adjustment, so there was
no unadjusted control. Redone properly against known raw prices: AAPL closed ~$499
on 2020-08-28 unadjusted; the series returns $124.81 alongside a `Stock Splits`
value of 4.0 on 2020-08-31. Split adjustment confirmed.

**Delisted coverage: the survivorship gap is NOT closable on free data.**

| ticker | fate | result |
|---|---|---|
| TWTR | acquired Oct 2022 | no history returned |
| SIVB | failed Mar 2023 | no history returned |
| FRC | failed May 2023 | no history returned |
| BBBY | bankrupt 2023 | **38 bars starting 2026-07-17, last close $3.82** |

**BBBY is the dangerous one.** It did not fail — it returned data for a *different
company* that now trades under the reassigned ticker. A 2019 Bed Bath & Beyond
event joined to that series would be priced against a security with no relationship
to it, and nothing would raise. Tickers are reused; a delisted ticker that errors is
safe because we notice, while a reused one is silently wrong.

**Guard added:** `has_estimation_window(bars, t0, min_trading_days=250)`. An event
is usable only if its ticker has a full estimation window of history *before* t0.
This was already required to fit the market model — making it an explicit check
rather than an assumption means it doubles as the reuse guard, and BBBY fails it
automatically. Simplification rather than a second mechanism.

### Step 5 — The event table (Phase 1 complete)

**Simplification: `master.idx` does not build the sample.** It is the
survivorship-free enumerator, but delisted companies cannot be priced on any
source we have, so the universe collapses to survivors at the price join
regardless. Enumerating companies we can never use would cost ~10x the requests
for nothing. `index.py` stays as the module that *measured* the loss; discovery
for the actual sample runs off `company_tickers.json` + the submissions API.

**A real API flaw found by my own measurement script.** `events_for_cik(item="")`
returned zero events while looking like "no filter" — `item_codes("")` is `[]`, so
`"" in []` is False. Changed to `item=None` for no filter, with a regression test
that pins all three cases including the empty-string trap.

**The funnel**, 150 random currently-listed CIKs, 2015-01-01 onwards:

| stage | count | kept |
|---|---|---|
| CIKs sampled (listed today) | 150 | |
| ...that file Item 2.02 8-Ks | 83 | 55.3% |
| 8-K filings since 2015 (any item) | 10,564 | |
| ...carrying Item 2.02 | 3,115 | 29.5% |
| ...ticker has price history | 3,115 | 100.0% |
| ...has 250d window before t0 (reuse guard) | 3,007 | 96.5% |
| ...day 0 resolvable = **usable events** | **3,007** | 100.0% |

36.2 events per filing company over ~11 years — 3.3/year, consistent with quarterly
earnings and a sanity check that we are not double-counting amendments (8-K/A is a
distinct form string and is excluded).

**Extrapolated to all 8,013 listed CIKs: ~160,000 usable Item 2.02 events.**
Before any market-cap or liquidity filter, so the mid-cap band will cut it
substantially — but sample size is not going to be this project's problem.

**Corrected acceptance-time distribution** (n=3,115, vs step 2's n=403):

| | step 2 (15 filers) | step 5 (150 CIKs) |
|---|---|---|
| pre-market <09:30 | 18.9% | **39.8%** |
| in session | 8.7% | 9.6% |
| after close 16:00–17:30 | 70.5% | **45.6%** |
| late >17:30 | 2.0% | 4.9% |

The bimodal shape is real and the outside-session total barely moves, but
pre-market releases are twice as common as the thin sample implied.

**An accidental verification of the day-0 logic.** Timing implies 39.8% + 9.6% =
49.4% of events should map to a same-day session. The day-0 mapping, computed
independently through each ticker's own trading calendar, produced **49.9%**. Two
routes to the same number.

**Not built, deliberately: the market-cap filter.** Decision 2 specifies a
$300M–$5B band, but `yfinance.info["marketCap"]` is *current* market cap — using it
to filter a 2016 event is look-ahead bias, precisely the Phase 3 refusal. Point-in-time
market cap needs shares outstanding from XBRL (`dei:EntityCommonStockSharesOutstanding`)
multiplied by the price at t0. That belongs with the features, not here.

---

## Phase 2 — Label construction

### Step 1 — Abnormal returns

Market model fitted on `[-250, -30]` trading sessions, single-factor, OLS.
The 30-session gap keeps any pre-announcement run-up out of the beta estimate;
inside the fit, beta would absorb the very movement we are trying to measure.

**Worked example — PENN, Item 2.02, t0 = 2025-05-08 07:01 EDT** (pre-market, so
day 0 is the same session):

| | vs SPY | vs VTI |
|---|---|---|
| alpha | +0.000019 (+0.5%/yr) | +0.000051 (+1.3%/yr) |
| beta | 1.6098 | 1.6282 |
| resid sd | 3.11%/day | 3.09%/day |
| R^2 | 0.170 | 0.182 | 

Day 0: raw return **-2.67%** while the market was **+0.70%** -> abnormal
**-3.80%**. The raw number understates the bad news by more than a point,
which is the entire argument for doing this at all.

**Market proxy settled empirically.** VTI beats SPY by 0.012 of R^2 and 0.02 of
beta. The difference does not matter; SPY stays the default and this is not
worth revisiting.

**The finding that matters.** PENN's CAR over 20 sessions is **-10.87%**, and its
20-day noise floor is `3.11% * sqrt(20)` = **13.9%**. The event is *smaller than
its own noise*. Measured across 887 events from 25 tickers, PENN is typical, not
unusual:

| | p10 | p25 | median | p75 | p90 |
|---|---|---|---|---|---|
| resid sd (daily) | 1.16% | 1.56% | **2.37%** | 3.64% | 5.92% |
| \|CAR_H\| (H=20) | 1.16% | 3.34% | 7.99% | 15.76% | 27.08% |
| \|CAR_H\| / noise floor | 0.12 | 0.36 | **0.75** | 1.38 | 2.15 |

**The median Item 2.02 event produces a 20-day CAR smaller than one standard
deviation of accumulated noise.** Fraction clearing the floor:

| H | >=1 sd | >=2 sd | >=3 sd |
|---|---|---|---|
| 5 | 48.9% | **22.3%** | 9.5% |
| 20 | 36.9% | **11.8%** | 2.8% |
| 60 | 35.8% | 8.9% | 2.4% |

Meanwhile the day-0 reaction is perfectly visible against a *daily* band: median
\|AR_0\| = 3.34% = **1.35 daily sd**. The signal is there on day 0 and gets buried
by accumulating noise, exactly as `sigma*sqrt(H)` predicts. H=60 is strictly worse
than H=20; more window, no more signal.

**The central tension, now quantified.** Short H detects far more events but
leaves latency almost no room to vary (at H=5, daily resolution gives six possible
values, and ~50% of events already resolve on day 0). Long H gives latency range
but only ~12% of events have a detectable signal at all. **This is the tension
intraday data exists to resolve** -- v1 is not a refinement, it is the fix for the
core measurement problem.

**Predictions recorded now, to be checked later.** At H=20 with k=2 we should
expect roughly **88% censoring**. The design already treats that as information
rather than loss -- censored events are the no-impact class -- but it means the
Kaplan-Meier gate will almost certainly fire, the cure fraction is real, and most
of the learnable signal will sit in the *detection* stage rather than the latency
stage. If the null simulation in step 3 shows a false-exit rate near 12% at k=2,
we are detecting at chance and the threshold has to move.

**Left for step 2.** Median R^2 is 0.11 -- the market explains little of these
stocks, so most of the "abnormal" return is idiosyncratic noise, and a *per-stock*
band is essential rather than a nicety. The estimation window also contains ~3
prior earnings days whose large moves inflate `resid_sd`; a robust sd would remove
them, though a back-of-envelope estimate puts the effect below 1% of the sd, so it
is worth testing rather than assuming.
