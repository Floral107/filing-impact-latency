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

### Step 1 — EDGAR client (commit 0eb0985)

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

### Step 2 — The noise band (a design I built, measured, and reversed)

**What the data says about abnormal returns**, on 230 estimation windows across
25 tickers:

| property | measured | implication |
|---|---|---|
| lag-1 autocorrelation | -0.023 (below -0.05 in 40% of windows) | bid-ask bounce, Roll (1984) |
| sd(CAR_20) / (sigma*sqrt(20)) | 0.879 (p10 0.67, p90 1.08) | CAR grows *slower* than sqrt(tau) |
| q95(\|CAR_20\|) / (1.96*sigma*sqrt(20)) | 0.884 | after dividing out scaling: **1.006** |
| robust sd (1.4826*MAD) / sd | 0.755 | daily AR is genuinely fat-tailed |

Two of these overturn assumptions:

**The SPEC's "empirical or bootstrapped, not an assumed normal" was half right,
for the wrong reason.** The normal *shape* is fine — once the scaling is divided
out the empirical 95th percentile is 1.006x the normal one, because a tau-day CAR
is a sum of tau daily returns and the CLT pulls it back. It is the sqrt(tau)
*scale* that breaks.

**My "<1% of the sd" estimate for estimation-window contamination was wrong.**
Robust sd is 24.5% below plain sd. But I was estimating the wrong thing: that
figure is total fat-tailedness across many outlier days, not the ~3 prior earnings
days I had in mind. It also turns out not to matter, because k is calibrated
against the actual distribution, so any constant rescaling of the band is absorbed.

**Then the reversal.** Since sqrt(tau) is wrong by ~12%, the obvious move is to
measure sigma_i(tau) directly from overlapping windows, and I built exactly that.
Testing its stability killed it:

| | p10 | median | p90 |
|---|---|---|---|
| split-half ratio of sigma_i(20) | 0.530 | 0.966 | 1.751 |
| 220d band / 720d band | 0.612 | 0.942 | 1.298 |

The band moves ~35% between halves of the same estimation window, and only 48%
of 220-day bands land within +-20% of the 720-day estimate. A band that unstable
moves the label for every event near the threshold.

**Decomposing it says which half is broken:**

| | split-half log-corr | typical half-to-half move |
|---|---|---|
| sigma_i(1), daily sd | **0.790** | 24% |
| rho_i = sd(CAR_20)/(sigma*sqrt(20)) | **0.089** | 29% |

Daily sd is persistent and worth estimating per stock. The scaling ratio is
noise: the per-stock spread of 0.55-1.10 is what you get estimating a parameter
from ~11 independent 20-day windows, not real cross-sectional variation.

**So the band simplifies rather than gets patched.** `sigma_i(tau) =
sigma_i(1)*sqrt(tau)`, with rho folded into the calibrated k -- a pooled constant
multiplying the whole band is precisely what k already is. This costs the
per-stock scaling variation we just proved is noise, and buys a band resting on
~220 independent observations instead of ~11.

`car_sd` survives as the diagnostic that justified the decision, with a test
pinning that it still detects the autocorrelation the band deliberately ignores.

**Consequence for step 3.** k must be calibrated on *real* abnormal returns, not
from normal theory: the ~12% scaling gap only shows up if the null simulation
preserves the actual serial correlation. An IID resampling would silently
reproduce sqrt(tau) and hand back a mis-calibrated k.

### Step 3 — The null simulation (the result that reframes the project)

**Method: placebo windows, not synthetic paths.** Step 2 established that any
resampling destroying serial correlation would reproduce sqrt(tau) scaling and
return a mis-calibrated k. So the null is built from *real* AR paths at dates
where the filer made no 8-K (blocking +-H sessions around every 8-K, any item),
each with its own point-in-time market model and sigma_i(1). Autocorrelation, fat
tails and volatility clustering are preserved exactly, because it is the data.
The residual caveat: a random window still contains uncatalogued news, so the
false-exit rate is an upper bound on pure noise -- the safe direction for calibration.

885 real Item 2.02 events, 1,223 placebo windows, 25 tickers, H=20.

**1. k=2 was badly miscalibrated.** Exit rates:

| k | placebo | real | excess |
|---|---|---|---|
| 1.5 | 35.8% | 67.6% | +31.8pp |
| 2.0 | **17.6%** | 50.8% | +33.3pp |
| 2.5 | 10.2% | 39.1% | +28.9pp |
| 3.0 | 6.5% | 30.5% | +24.0pp |

The SPEC's placeholder k=2 would have run a **17.6%** false-positive rate, not 5%.
Calibrating rather than assuming was not a nicety. **k = 3.34** hits 5%, and at
that level 25.8% of real events exit -- a 5x lift over the null.

**2. My step-1 prediction of ~88% censoring was wrong; actual is 49% at k=2.** I
computed it from terminal `|CAR_H| >= 2*sigma*sqrt(H)`, but the label is a *path
maximum*, not a terminal value: a path can exit early while the band is still
narrow, and with median |AR_0| = 1.35 sd many do exactly that on day 0. Different
statistic, different answer.

**3. The Brownian-bridge artifact is real, and visible.** Where exiting paths exit,
at k=3.34:

| share of exits | day 0 | 1-2 | 3-5 | 6-10 | 11-20 |
|---|---|---|---|---|---|
| real | **79.8%** | 11.4% | 3.9% | 1.8% | 3.1% |
| placebo | 27.4% | 19.4% | 11.3% | 16.1% | **25.8%** |

Placebo exits spread across the window with mean session 5.4; real exits pile onto
day 0 with mean 0.9. Phase 0 predicted precisely this -- noise produces
mid-and-late latency labels while real impact resolves immediately.

**4. And that is the problem.** Decomposing the real events:

| | real | placebo | excess |
|---|---|---|---|
| exits on day 0 | 20.6% | 1.4% | **+19.2pp** |
| exits later | 5.2% | 3.7% | +1.5pp |

Day-0 detection is almost entirely signal. **The late-resolving tail is mostly
noise** -- only ~29% of "slow" labels carry any excess over the null.

**Conclusion.** At daily resolution the latency label is ~80% zeros with a
noise-dominated tail. Fitting a survival model to it would produce something that
looks like a latency model and is actually a detection model -- the exact failure
mode flagged in Phase 0 ("a magnitude model wearing a latency costume"). The
market absorbs earnings news inside the first session, so **the target variable
lives below the resolution of the data**.

What survives: the **detection** stage is strongly learnable (5x lift over null),
and this is a legitimate, publishable negative result about daily-resolution
event-study latency. What it costs: latency itself cannot be modelled on v0 data,
and intraday is not a refinement but the only route to the research question.

### Step 4 — Pivot to intraday: the data survey

Step 3 showed the target variable lives below daily resolution. Decision taken:
pivot to intraday rather than settle for the detection model. Before buying data,
established what is obtainable free.

**yfinance intraday limits, measured not assumed:**

| interval | span obtained | usable? |
|---|---|---|
| 1m | 9 days | no |
| 5m / 15m / 30m | 86 days | no |
| **60m** | **1,064 days (~2.9 years)** | **yes** |
| 1d | 11,794 days | (v0) |

**Hourly is the sweet spot, and it is exactly SPEC decision 5's unit.** 7 bars per
6.5-hour session. 11 of 12 sampled tickers returned data, median span 1,064 days.
**~50,000 Item 2.02 events** fall inside the window (30.2% of the 2015+ sample).

**730 days is a hard rolling cap**, not a default: Yahoo refuses older ranges
outright. The window slides forward, so *history we do not capture is lost
permanently*. The cache is the archive, and `hourly_bars` merges each fetch into
it rather than replacing it. **This is time-sensitive** -- every week we wait,
a week of the oldest data becomes unreachable.

**Split adjustment verified** (having got this wrong once on daily bars): BTAI's
1-for-16 reverse split shows as a 14.8% day-over-day move in the hourly series,
not 1500%. LODE likewise. Adjusted.

**The merge-across-a-split trap.** Cached bars were adjusted as of their fetch
date; a later fetch re-adjusts the whole series, so naive concatenation puts a
fake jump at the seam. `_merge` measures the adjustment change on the overlap the
two fetches share and rescales the older part by it -- self-correcting, no split
calendar needed. Tested with a synthetic 4:1 re-adjustment.

**Free intraday liquidity signal.** Thin names return fewer than 7 bars/session
(NATH 5.0, HNNA 4.4, TXMD 6.2) because they do not trade every hour. Bars per
session is a direct, cheap measure of intraday liquidity, and it is exactly the
population where hourly labels will be least trustworthy.

**The problem this creates for step 5.** Hourly bars are *not exchangeable*.
Slot 0 carries the overnight gap -- one bar of elapsed trading time holding ~17.5
hours of calendar risk -- and the last slot spans only 30 minutes. Intraday
volatility is also U-shaped. So `sigma*sqrt(n)` is wrong here in a much bigger way
than the ~12% seen on daily bars, and the band must be built from a **per-slot
cumulative variance profile**:

    sigma(n) = sqrt( sum of per-slot variances over the first n bars after t0 )

which reduces to sigma*sqrt(n) when slots are homoskedastic. `slot_of_day`
exposes the position needed to estimate it.

### Step 5 — The intraday band, and where the latency actually is

**Band.** Hourly bars are not exchangeable, so `sigma*sqrt(n)` is replaced by a
per-slot cumulative variance profile: `sigma(n) = sqrt(sum of var[slot] over the
first n bars)`, using the *real* slot sequence of the path's bars rather than
assuming they advance modularly. It reduces to `sigma*sqrt(n)` exactly when slots
are homoskedastic. `normalised_path` now takes a band array, so daily
(`sqrt_band`) and hourly (`cumulative_band`) share one labeller.

The band works: the intraday null gives a 7.6x lift (37.9% real exit vs 5% null)
against daily's 5x.

**Event anchor.** `first_reactable_bar` takes the first bar whose *start* is at or
after t0. A bar already underway when t0 landed holds pre-event prices, so using it
would leak the counterfactual into the label. For in-session filings this discards
up to one bar of real reaction -- the conservative direction.

**A silent pandas bug, found and fixed.** `events_for_cik` returned a DataFrame
with **zero columns** for any filer with no 8-K in the window. `.apply` over an
empty Series yields *object* dtype, and pandas reads a non-bool Series in `df[...]`
as column selection rather than a row mask. No exception, correct `len()`, lost
schema. It hit **43 of 150 filers (29%)**. Earlier funnel counts are unaffected
(they only tested `len()`), but any caller touching a column crashed. `.astype(bool)`
on the mask, with a regression test.

**First hourly null: hourly alone changes nothing.** 81.8% of real detections land
in bar 0, against daily's 79.8%. Moving to hourly did not split the mass.

**But the split by market state explains why.** Within the same 27 tickers, H=35
bars (5 sessions), k=3.46 calibrated on placebo:

| | n | exit rate | bar 0 | bars 1-6 | later | median |
|---|---|---|---|---|---|---|
| **t0 in-session** | 86 | 11.6% | **40.0%** | **60.0%** | 0.0% | **2 bars** |
| t0 outside session | 179 | 27.4% | **75.5%** | 18.4% | 6.1% | 0 |
| placebo | 618 | 5.0% | 22.6% | 45.2% | 32.3% | 5 |

**The bar-0 concentration is an artifact of the market being closed.** When news
arrives outside trading hours, the opening auction is the first chance to react and
it takes it -- latency is not zero, it is *unobservable*, bounded below by market
closure. When the market is open at t0, a real latency distribution appears: only
40% resolve immediately, 60% resolve later in the same session, **median ~2 hours**.

**So the research question is answerable, on the in-session subsample.** Caveats,
stated plainly:

* **Tiny sample.** 11.6% of 86 is ~10 exiting events. The 40/60 split rests on ten
  observations and is very noisy.
* **Selection.** In-session events exit at 11.6% vs 27.4% outside -- companies save
  big news for outside hours, so in-session events are systematically smaller. The
  latency measured on them may not generalise.
* In-session events show **0% late exits** against placebo's 32.3%, which does
  suggest the fast resolutions are signal rather than noise.

**Scaling it.** In-session share is 4.9% of Item 2.02 events -- ~2,457 in the hourly
window across all listed CIKs, giving ~285 observed latencies against ~2,170
censored. Thin for a feature-rich model but a legitimate survival dataset.

**The obvious lever: other 8-K item types.** Item 2.02 is tied to the earnings
release ritual, which is deliberately scheduled outside trading hours. Items like
5.02 (officer departure) and 1.01 (material agreement) have no such convention and
should be far more likely to land in-session. All 8-Ks outnumber 2.02 by 3.4x
(10,564 vs 3,115 in the Phase 1 funnel), so widening the item filter is the
cheapest route to a usable in-session sample.

### Step 6 — Widening beyond Item 2.02 (hypothesis rejected)

**Hypothesis.** Earnings releases are deliberately scheduled outside trading
hours, so items without that convention (7.01 Reg FD, 5.02 officer departure,
1.01 material agreement) should land in-session far more often and give a bigger
observable sample. **Rejected on both counts.**

**In-session share by item** (37,206 item-events, 575 tickers, since 2023-10):

| item | description | events | in-session | share | scaled to 8,013 CIKs |
|---|---|---|---|---|---|
| 9.01 | Financial statements & exhibits | 13,087 | 980 | 7.5% | (not an event) |
| 7.01 | Regulation FD disclosure | 4,233 | 345 | 8.2% | 3,456 |
| 8.01 | Other events | 4,049 | 288 | 7.1% | 2,885 |
| 2.02 | Results of operations | 4,974 | 282 | **5.7%** | 2,825 |
| 5.02 | Director/officer departure | 2,947 | 231 | 7.8% | 2,314 |
| 1.01 | Material definitive agreement | 2,577 | 187 | 7.3% | 1,873 |
| 5.07 | Shareholder vote results | 1,379 | 186 | **13.5%** | 1,863 |

2.02 is the lowest at 5.7%, so the scheduling effect is real -- but every other
item sits at 7-8%, not the 20%+ the hypothesis needed. **9.01 is not an event at
all**: it is the attachment marker that accompanies nearly every other item, and
must be excluded from any item filter. 5.07 has the highest in-session share
(shareholder meetings happen during the day) and almost certainly the least price
impact.

**Impact by item, in-session only** (101 cached tickers, k=3.53 calibrated):

| item | n | exit rate | lift over null | bar 0 | bars 1-6 | median |
|---|---|---|---|---|---|---|
| 2.02 | 87 | 10.3% | 2.1x | 44.4% | 55.6% | 1 |
| 7.01 | 82 | 9.8% | 2.0x | 50.0% | 50.0% | 0 |
| 8.01 | 53 | 7.5% | 1.5x | 50.0% | 25.0% | 1 |
| 5.02 | 37 | 8.1% | 1.6x | 33.3% | 66.7% | 2 |
| **outside session** | 2,369 | 18.8% | 3.8x | 73.1% | 14.6% | 0 |

No item beats 2.02. The in-session latency *shape* replicates across all of them
(33-50% in bar 0, remainder spread later), which is reassuring -- it is not a 2.02
artifact -- but none of them is a richer source.

**Consequence: use the union, not a better item.** Since no item dominates, take
all material items (excluding 9.01 as an attachment marker and 5.07 as
non-price-moving) to maximise N. Rough scaling: ~12,600 in-session 8-Ks across the
listed universe in the hourly window, ~9% exiting -> **~1,130 observed latencies
against ~11,500 censored**. Thin for a feature-rich model, comparable to many
published event studies.

**The problem this exposes, and it is the central one.** Precision:

| | exit rate | null | implied precision |
|---|---|---|---|
| in-session | ~9-10% | 5% | **~50%** |
| outside session | 18.8% | 5% | ~73% |

**About half of in-session "detections" are false positives.** And the false
positives are not neutral: placebo exits follow the Brownian-bridge pattern, spread
late across the window, so noise contamination **biases the measured latency
distribution upward**. The observed in-session median of 1-2 bars is therefore an
*over*-estimate of true latency.

The trade-off is now fully quantified and it is the project in one table: outside
the session, detection is clean (73% precision) but latency is unobservable (73% in
bar 0). In-session, latency is observable but half the labels are noise.

**Two routes out, both testable:**

1. **Raise k.** Trades N for precision. Needs a sweep of precision vs surviving
   sample size before committing.
2. **Deconvolve.** The null exit-time distribution is *known* -- it is measured
   directly from placebo windows. The observed distribution is
   `p * signal + (1-p) * null` with `p` identified by the lift, so the signal
   distribution can be recovered rather than merely contaminated. This is the more
   honest route and it uses work already done.

### Step 7 — Deconvolution: latency is real, and the slow tail was all noise

921 tickers, all material 8-K items, since 2023-10. **1,362 in-session events**,
22,701 outside-session, 13,452 placebo windows. k=3.49 calibrated to a 5% null.

In-session exit rate R=11.3% against null F=5.0%, so **p = 55.8%** of observed
in-session exits are attributable to real impact.

**The mixture fits.** Clipped negative mass **0.001** -- essentially zero. The
observed exit-time distribution really is `p*signal + (1-p)*null`; that is a
measured fact here, not an assumption imposed on the data.

| bin | observed | null | **SIGNAL** | 90% CI |
|---|---|---|---|---|
| bar 0 | 40.3% | 19.0% | **57.0%** | [44.7%, 67.4%] |
| bars 1-2 | 20.1% | 18.4% | **21.5%** | [11.8%, 30.4%] |
| bars 3-6 | 14.9% | 16.9% | **13.3%** | [5.0%, 21.6%] |
| bars 7-13 | 13.0% | 19.0% | **8.2%** | [0.0%, 15.5%] |
| bars 14+ | 11.7% | 26.6% | **0.0%** | [0.0%, 8.2%] |

**Three findings.**

1. **The correction moved mass earlier, as predicted.** Bar 0 goes from 40.3%
   observed to 57.0% signal. Contamination *was* biasing measured latency upward,
   in the direction the Brownian-bridge argument said it would.

2. **The slow tail is entirely noise.** Bars 14+: observed 11.7%, null 26.6%,
   signal **0.0%** with CI [0%, 8.2%]. Essentially no genuinely-impacted in-session
   event takes more than ~13 bars (two sessions) to resolve. Every apparently-slow
   event was a placebo-like path.

3. **But latency is real.** 43% of signal mass sits *after* the first bar --
   21.5% in bars 1-2, 13.3% in bars 3-6, 8.2% in bars 7-13. The 90% CI on bar 0
   is [44.7%, 67.4%], which firmly excludes the instantaneous-absorption null of
   100%. **Roughly 57% of in-session impact lands within the first hour and 43%
   arrives later, essentially all of it inside two sessions.**

**This is the project's answer.** Latency exists, is measurable, and lives on a
scale of hours -- but only for the ~5% of 8-K events that arrive while the market
is open. For the other 95% the opening auction absorbs the news and latency is
unobservable rather than zero.

**The limitation that shapes Phase 4.** Deconvolution corrects the *aggregate*
distribution; it cannot say which individual events are signal and which are noise.
A survival model fitted to the raw labels would still learn a contaminated target.
The right tool is a **mixture-cure survival model** -- each event carries
probability p of being a genuine impact -- which is exactly what SPEC decision 7
deferred behind the Kaplan-Meier gate. The gate can now be considered fired: with
p=55.8%, the cure fraction is real and large.

**Sample size going in.** 154 in-session exits from 921 tickers, ~56% of them
signal. Scaling to the full listed universe gives roughly 400-600 observed
in-session latencies against ~10,000 censored. Thin, and the 90% CIs above show
what that buys: enough to establish that latency exists and roughly where its mass
sits, not enough for a feature-rich model of it.

---

## Phase 3 — Features

### Step 1 — The point-in-time guard

Built before any feature, because a leak does not fail loudly: it shows up as
suspiciously good performance.

**The insight that shaped it: a timestamp is not when the data became known.**
A daily bar stamped 2024-03-06 covers that whole session and is complete only at
the 16:00 close. An hourly bar stamped 10:30 runs to 11:30. Comparing the raw
stamp against t0 therefore admits the very bar holding the reaction. `before`
takes a `known_after` offset -- session close for a naive daily index, one hour
for an aware intraday one -- and compares *completion* against t0. The 30-minute
final bar is treated as a full hour, excluding it slightly early; conservative is
the right direction for leakage.

Two cutoffs, deliberately different:

* `before(...)` is strict (`known_at < t0`) -- market data at or after t0 is future.
* `assert_point_in_time(...)` allows `source_ts <= t0` -- the event's own
  attributes (timestamp, form, item codes, filing text) are known exactly at t0.

**Two bugs in my own first version, both leaks, both found by writing the tests:**

1. `before` compared raw stamps, so the bar containing t0 was readable.
2. `assert_point_in_time` ordered its two `if` clauses so `.tz_convert` ran
   *before* the guard checking for a timezone -- it crashed on any naive source
   timestamp instead of handling it.

**The guard bites on real data**, PENN:

| t0 bucket | naive slice | guarded | |
|---|---|---|---|
| pre-market 2023-11-02 07:00 | 0.0458 | **0.0330** | naive reaches into 2023-11-02 |
| after-close 2024-03-21 16:18 | 0.0273 | 0.0273 | correctly identical |

Realised volatility **inflated 39%** on the pre-market event by a naive slice that
pulls in the event day's own bar. Realised vol correlates with impact magnitude, so
that leak would have made the model look predictive. The after-close case shows no
difference, which is right: at 16:18 the session is complete and legitimately known.

**Timezone handling is explicit.** Daily bars are tz-naive, hourly bars and t0 are
tz-aware ET. Stripping the tz shifts by 4-5 hours and by a *different* amount in
summer and winter -- the Phase 1 step 2 error in a new place. Naive stamps are read
as ET; a naive t0 against an aware index is refused rather than guessed.

### Step 2 — The feature set

Scoped to the sample Phase 2 produced (~400-600 observed in-session latencies),
not the ~160,000 events Phase 1 counted. 15 features: 10 from the event, 5 from
prices.

| group | features | hypothesis |
|---|---|---|
| event | item dummies (2.02, 7.01, 8.01, 5.02, 1.01), n_items | latency plausibly differs sharply by announcement type |
| clock | hour_of_day, in_session, day_of_week, is_friday | DellaVigna-Pollet: Friday gives 15% weaker immediate, 70% stronger delayed response |
| pre-event | runup_5d, runup_20d, abnormal_volume | anticipation -- if the market already knew, less remains to arrive after t0 |
| firm | realised_vol_20d, log_dollar_volume | a noisier stock needs a bigger move to clear its band; Hong-Lim-Stein say thin names diffuse slower |

Event and clock features are leak-free by construction: they come from the filing
and its timestamp, known exactly at t0. Everything touching prices goes through
`before` and reports `last_known` as its source.

**Deliberately not built, and why.** Lazy Prices textual novelty and
Loughran-McDonald dictionary counts both need filing documents fetched and parsed
-- substantial work, and with ~500 observed events text features would near-
certainly overfit. Point-in-time market cap needs shares outstanding from XBRL and
is largely collinear with dollar volume at this sample size.

**The test that matters.** An in-session t0 must not see its own session's bar.
The test spikes the close on t0's own date by 5x and asserts `runup_5d` does not
move; the mirror test uses an after-close t0 and asserts it *does*, because at
16:22 the session is complete and that information is legitimately available.

**Fixed during verification: silent NaN.** The first version returned
`float("nan")` when baseline volume was zero, producing 239 non-finite values
across 5,153 real events (194 log_dollar_volume, 45 abnormal_volume). A name with
no traded volume has no latency to measure, and a NaN would have been imputed or
dropped somewhere downstream without ever being counted. Now it raises and is
counted as a rejection.

**On 300 CIKs, all material items, since 2023-10:**

| | count |
|---|---|
| events with full features | 4,959 |
| ...in-session | 377 |
| rejected: untradeable | 194 |
| rejected: short history | 82 |
| non-finite values | **0** |
| leak-assertion failures | **0** |

Scaling to the listed universe: ~10,000 in-session events with full features,
~1,100 of them expected to produce an observed latency at the calibrated k.

---

## Phase 4 - Models

### Step 1-2 - Dataset assembly and naive baselines

**Dataset.** 3,396 in-session events from 921 tickers, 319 observed (9.4%),
3,077 censored. Event-level funnel:

| stage | count |
|---|---|
| outside session (latency unobservable) | 69,782 |
| no material item (9.01/5.07 only) | 4,664 |
| insufficient bars / no variance profile | 1,205 |
| **kept** | **3,396** |

The 9.4% exit rate matches the deconvolution's 11.3% closely enough to confirm
the consolidated `event_path` did not drift from the analysis script it replaced.
A 40-ticker smoke test had shown 2.3%, which was small-sample noise (5 expected,
1 observed) rather than a bug -- worth checking rather than assuming either way.

**The censoring demonstration, on real data:**

| | |
|---|---|
| naive median of *observed* durations | **1 bar** |
| Kaplan-Meier median | **UNDEFINED** |
| S(H), share never resolving | **90.6%** |

S(t): 0.966 at t=0, 0.952 at t=1, 0.946 at t=2, 0.930 at t=6, 0.917 at t=13,
0.906 at t=35. The naive median is not a worse estimate of the same quantity --
it answers a different question, computed over the 9.4% that resolved, which are
exactly the fast ones.

**The KM gate has fired decisively.** The curve plateaus at 0.906 and never
approaches 0.5. A ~90% cure fraction means the mixture-cure component is
mandatory, not optional.

**Baselines (Harrell's C):**

| baseline | C-index | vs constant |
|---|---|---|
| constant | 0.5000 | - |
| by 8-K item | **0.6385** | +0.1385 |
| by liquidity decile | 0.5532 | +0.0532 |

**CORRECTION to step 6.** I recorded that no item beats 2.02 for in-session
impact, all clustering at 7.5-10.3%. On 3,396 events instead of 273:

| item | n | exit rate |
|---|---|---|
| **2.02 Results** | 745 | **17.9%** |
| 7.01 Reg FD | 761 | 8.5% |
| 8.01 Other events | 724 | 7.3% |
| 5.02 Officer departure | 614 | 6.2% |
| 1.01 Material agreement | 327 | 5.2% |

Earnings carry 2-3x the impact rate of any other item. The step-6 estimate came
from n=87 and was too noisy to see it. Widening the item filter was still the
right call -- it took observed events from 133 to 319 -- but the stated reason
("no item is richer") was wrong.

Liquidity shows no clean monotone effect (decile 0: 9.1%, decile 3: 12.4%,
decile 9: 8.8%), which does not support the Hong-Lim-Stein prediction here --
though see the caveat below before reading anything into that.

**Caveat on the C-index at this censoring rate.** With 90.6% censored, a risk
score built from group exit rates ranks mostly *whether* impact is detected, not
*when*. The 0.6385 is real signal but largely detection signal. Separating the two
is exactly what the mixture-cure model is for, and until it is fitted these
baselines should be read as detection baselines.

### Step 3 - Discrete-time hazard: detection is learnable, timing is not

Rebuilt against the full 9,415-ticker archive: **5,725 in-session events from
1,508 tickers, 595 observed (10.4%)** -- 69% more observed events than the
5,205-ticker build. Temporal split, train 2024-04..2026-01 (4,293 events, 434
observed), test 2026-01..2026-09 (1,432 events, 161 observed). Person-period
expansion gives 141,580 rows from 434 resolutions.

**Fitted baseline hazard**, and it reproduces the deconvolution independently:

| bucket | per-interval hazard | implied share of resolutions | observed |
|---|---|---|---|
| bar 0 | 0.0344 | 36% | 35.7% |
| bars 1-2 | 0.0090 | 19% | 21.3% |
| bars 3-6 | 0.0043 | 18% | 17.6% |
| bars 7-13 | 0.0018 | 13% | 13.5% |
| bars 14+ | 0.0006 | 14% | 11.9% |

**Covariates** (clustered by event), significant at p<0.05:

| feature | coef | z | reading |
|---|---|---|---|
| abnormal_volume | +0.254 | 7.19 | elevated pre-event volume -> faster |
| item_2_02 | +0.256 | 4.27 | earnings resolve faster than other items |
| hour_of_day | -0.187 | -3.70 | later filings resolve slower |

**Out-of-sample C-index:** constant 0.5000, item baseline 0.6351, hazard model
**0.6602**.

**But the gain is not real.** Bootstrapping the difference on the test set:

| | |
|---|---|
| point estimate | +0.0251 |
| 95% bootstrap CI | **[-0.0118, +0.0637]** |
| P(gain > 0) | 91.9% |

The hazard model does **not** reliably beat a five-way lookup on 8-K item type.

**And the diagnostic that matters more.** Among the 161 test events that actually
resolved, the rank correlation between predicted risk and observed duration is
**+0.005** for the hazard model and -0.053 for the item baseline. Both are
indistinguishable from zero.

**So the entire C-index of 0.66 is detection signal, not timing signal.** The
features predict *whether* an event's impact ever clears the band; they predict
*when* it does, conditional on it happening, not at all. This is exactly the
failure mode flagged before fitting, now measured rather than anticipated.

Power: with 161 observed events a rank correlation above ~0.16 would have been
detectable. We see 0.005. Small timing effects are not excluded, moderate ones are.

**Two hypotheses I wrote down have the wrong sign**, both marginal (p~0.07):

* `realised_vol_20d` +0.078. I predicted negative -- a noisier stock needs a
  bigger move to clear its own band, so it should look slower. The band is
  per-stock normalised, so that channel should already be neutralised; a positive
  sign may mean volatility proxies event magnitude instead.
* `runup_5d` -0.073. I predicted positive via anticipation (the market already
  knew, so less remains to arrive). Negative instead, which is what Hong-Stein
  gradual diffusion would predict: a run-up is drift already in progress, and such
  events keep diffusing slowly.

`is_friday` is -0.054, p=0.45 -- the DellaVigna-Pollet direction but nowhere near
significance. With 595 observed events there is no power for it.

**What this means for the project.** Latency exists -- the deconvolution put 43%
of signal mass after bar 0 with a CI excluding instantaneous absorption. But it is
not predictable from these features. That is a legitimate finding, and it is
different from "the pipeline is broken": the same pipeline recovers detection
signal at 0.64-0.66 out of sample and reproduces the deconvolution's bucket shares
from an independent fit.

### Step 4 - Mixture cure: a hypothesis of mine, tested and rejected

Built to separate "will impact ever arrive" from "when, given it does", because
the plain hazard model's single C-index hid an empty timing half.

**Three bugs the model exposed, two of which would have shipped silently.**

1. *EM lands in the wrong basin from a neutral start.* On synthetic data with
   pi=0.25, starting censored events at w=0.5 gave pi=0.48, S_u(H)=0.42, loglik
   -1514.0; a low start gave pi=0.27, S_u(H)=0.03, loglik **-1508.8**. The
   likelihood itself says the second is better. The failure self-reinforces:
   half-weighted zeros drag the hazard down, a low hazard keeps S_u(H) high,
   which keeps the weights high.
2. *Every horizon below 14 was broken.* `_design` always emitted five bucket
   dummies, but a bucket the horizon cannot reach is an all-zero column ->
   rank-deficient design, IRLS dying with a bare "Singular matrix". Invisible at
   H=35; only surfaced when the test horizon was shrunk for speed.
3. *The no-cure-fraction case crashed instead of degrading.* With everyone
   susceptible the cure logit separates perfectly.

Also: `hazard_grid` rebuilt an identical design matrix on every EM iteration.
Hoisting it took the cure test file from **2,600s to 107s**.

**I hypothesised the mixture was not identified on this data. It is.** The first
real-data fit looked degenerate -- pi=0.478 with S_u(H)=0.693, meaning
"susceptibles" mostly did not resolve either, and the winning start was the known-
bad w=0.5. The identification test (1,200-event subsample, 60 iterations per start):

| init | loglik | pi | S_u(H) | implied S(H) |
|---|---|---|---|---|
| **0.02** | **-673.7** | **0.117** | **0.070** | 0.891 |
| 0.10 | -676.5 | 0.144 | 0.216 | 0.887 |
| 0.30 | -680.4 | 0.324 | 0.564 | 0.859 |
| 0.50 | -682.6 | 0.516 | 0.731 | 0.861 |

A 9-unit likelihood spread, monotone in the start, and the best solution is
coherent: ~12% susceptible, susceptibles genuinely resolving, implied S(H)=0.891
against KM's 0.896. **Not flat, therefore identified.**

The real fault was mine: multi-start picked its winner by comparing final
log-likelihoods across runs that had all hit the iteration cap without
converging. That comparison is meaningless, and on the full data it handed the
prize to the degenerate basin. Defaults are now low starts only, and `converged`
must be checked before a fit is believed.

**Standard errors from the EM fit are invalid** and are not reported. Fractional
weights are passed to statsmodels as `freq_weights`, which means "this row occurs
N times", so errors are computed as if there were ~150,000 independent
observations rather than 434 resolutions. The point estimates are the correct
weighted M-step; the inference is not. Proper errors need Louis' method or a
bootstrap.

### Step 5 - Bootstrapping the timing correlation: no signal, and how much data would settle it

The mixture-cure's timing correlation of +0.0989 was twenty times the plain
hazard's +0.005, which looked like the component separation had recovered
something. Bootstrapped over the 161 resolved test events, 4,000 resamples, plus
a permutation null:

| model | rho | 95% bootstrap CI | permutation p |
|---|---|---|---|
| mixture-cure (timing part) | +0.0989 | **[-0.0553, +0.2552]** | 0.200 |
| plain hazard | -0.0052 | [-0.1617, +0.1565] | 0.940 |

**Both CIs straddle zero, and they overlap almost entirely.** The apparent 20x
improvement is noise. Neither model predicts *when* an event resolves, given that
it resolves.

A methodological worry that turned out not to matter: duration takes 36 discrete
values with ~36% of its mass at bar 0, so the asymptotic Spearman p-value's tie
handling is suspect. The permutation p (0.200) lands within 0.012 of the
asymptotic one (0.212), so the concern was real but the answer is unchanged --
worth checking rather than assuming either way.

**How much data would settle it.** Spearman's SE is about 1/sqrt(n-1), so at
n=161 it is 0.079 and the observed rho of 0.099 sits at z=1.25. Reaching z=1.96
at the same effect size needs SE=0.051, i.e. **~400 resolved events in the test
set** against the 161 we have.

That is reachable without new data. We hold **595 observed events** in total
(434 train, 161 test) and are spending three-quarters of them on training a
14-parameter model. **Walk-forward cross-validation would put every one of the
595 into a test fold at some point**, roughly tripling the effective evaluation
sample. If the true correlation really is ~0.1, that is the difference between
detecting it and not. This is the Phase 5 split the brief calls for anyway, so
it costs nothing extra.

**Caveat on what was bootstrapped.** The model is fitted once on the training set
and held fixed; only the evaluation is resampled. A full bootstrap would refit on
resampled training data too, at ~9 minutes per EM fit, which is hundreds of
core-hours. So these intervals *understate* total uncertainty, and the conclusion
-- no detectable timing signal -- is if anything strengthened by that.

---

## Phase 5 - Evaluation

### Step 1 - Purged walk-forward, and the timing signal comes back

**Two leaks in Phase 4's single 75/25 row-position cut, now measured:**

| leak | measured |
|---|---|
| a trading day split across the boundary | 2026-01-20: 3 events in train, 10 in test |
| training labels able to read test-period prices (five-session window) | 58 events within 10 days of the boundary |

**A third leak, in committed evaluation code.** `group_baseline` was called on
train and test concatenated, so each item's exit rate absorbed the test set's own
labels. Item baseline on that cut: **0.6351 as reported, 0.6253 with train-only
rates.** The baseline every Phase 4 model was compared against was inflated -- which
understated the models rather than overstating them.

**Protocol.** Expanding window, 5 test folds of ~800 events after a 30%
training-only block, boundaries snapped to calendar dates, training events within
10 calendar days of each boundary purged (Lopez de Prado 2018, ch. 7). Features
standardised and baseline rates estimated on training rows only.

| fold | test from | train n/obs | test n/obs | purged | C item | C hazard | C cure | C shuffled |
|---|---|---|---|---|---|---|---|---|
| 0 | 2024-12-30 | 1,685/180 | 800/89 | 35 | 0.5765 | 0.6046 | 0.6056 | 0.5303 |
| 1 | 2025-04-28 | 2,446/269 | 823/59 | 74 | 0.5932 | 0.6274 | 0.6413 | 0.4634 |
| 2 | 2025-08-15 | 3,229/326 | 780/80 | 114 | 0.6786 | 0.6401 | 0.6452 | 0.4812 |
| 3 | 2025-12-17 | 4,073/405 | 810/104 | 50 | 0.6028 | 0.6282 | 0.6412 | 0.5210 |
| 4 | 2026-04-30 | 4,844/503 | 792/78 | 89 | 0.6345 | 0.6829 | 0.6831 | 0.5491 |
| **mean** | | | | | **0.6171** | **0.6366** | **0.6433** | **0.5090** |

**The null test passes.** With labels shuffled among training events within each
calendar week, out-of-sample C collapses to 0.509. Nothing other than the features
is carrying the detection signal.

**Detection gain over the clean baseline: consistent, not established.** Both
models win in 4 of 5 folds (fold 2's baseline is unusually strong). Paired across
folds: hazard +0.0195 (t=1.30, p=0.26), mixture-cure +0.0262 (t=1.71, p=0.16).
Five folds cannot settle a gain this size.

**CORRECTION to Phase 4 steps 3 and 5 -- timing is weakly predictable.** Pooling
out-of-sample predictions across folds reached **410 resolved events on 235
days**, the ~400 the power calculation asked for. Rank correlation between
predicted conditional survival and actual duration, ranked within each fold
before pooling so a between-fold shift cannot pass for skill:

| model | rho | 95% CI, events iid | 95% CI, days resampled | permutation p |
|---|---|---|---|---|
| mixture-cure (timing part) | **+0.1284** | [+0.030, +0.224] | **[+0.020, +0.243]** | **0.011** |
| plain hazard | +0.0213 | [-0.075, +0.123] | [-0.084, +0.126] | 0.659 |

The single-cut estimate (+0.099 on 161 events) was the same effect, underpowered.
The combined hazard model still sees none of it: **the timing signal is only
recoverable once "whether" and "when" are modelled separately.**

**The obvious objection, checked.** Data from 2026-01-20 on had already been used
in the Phase 4 timing test, so the pooled result is partly a second look:

| subset | n | rho | 95% CI (days) | permutation p |
|---|---|---|---|---|
| never used in any timing test | 249 | +0.1340 | [-0.012, +0.281] | 0.034 |
| reused from the Phase 4 test | 161 | +0.1217 | [-0.056, +0.291] | 0.123 |

The effect size on data never seen before matches the reused period, so the pooled
result is not riding on it. Alone, the fresh subset is borderline: permutation
p=0.034 with a bootstrap interval that just includes zero.

**How much to believe it.** A real but small effect -- rho of 0.13 is about 1.7% of
rank variance -- with per-fold estimates from +0.003 to +0.233, none negative.
What would make it wrong or smaller than it looks:

1. It is conditional on the low-pi basin of a weakly identified mixture. pi landed
   at 0.110-0.121 in every fold from the same start, but the high-pi basin had the
   higher likelihood on the full data and was not evaluated.
2. The mixture-cure model was chosen after the hazard model failed, so this is not
   a pre-registered test of that model.
3. Day clustering turned out to matter little for resolved events (~1.7 per day),
   so event-level and day-level intervals barely differ. The dependence concern
   was real; its size here is small.

### Step 2 - Hand-audit and the clock check (the label is faithful; its clock is not)

The Phase 2 verification the brief asked for and I skipped: ten events plotted end
to end, plus a systematic check of whether `acceptanceDateTime` is the moment the
information actually reached the market. Figure: `data/interim/hand_audit.png`.

**The labelling code is faithful.** Recomputing every label found **1 of 5,725**
differing from the stored value (0.02%, a duration only, from the pct_change
fill fix). In all ten plotted panels the exit marker sits exactly where the path
leaves the band.

**But movement before t0 is far above the null**, against matched placebo windows
(same ticker, same slot of day, clear of every 8-K):

| bar | real mean \|z\| | placebo | diff, 95% CI (days) | real \|z\|>2 | placebo |
|---|---|---|---|---|---|
| -1 | 1.167 | 0.714 | +0.453 [+0.399,+0.504] | 14.3% | 4.8% |
| -2 | 1.019 | 0.722 | +0.297 [+0.240,+0.366] | 10.2% | 5.1% |
| -3 | 0.941 | 0.734 | +0.207 [+0.164,+0.250] | 9.7% | 5.0% |
| -7 | 0.818 | 0.726 | +0.093 [+0.059,+0.129] | 7.0% | 5.0% |

The placebo column is a clean null (5% of bars beyond 2 sd, as it should be), which
is itself a check that the per-slot normalisation works. The excess decays with
distance but is still there a full session before the filing.

**The sharpest version: the event day's opening bar**, for filings after 10:30, so
the open lies wholly before t0. A press release before the open with the 8-K
furnished later that morning is exactly the pattern that would show here:

| group | n | real \|z\| | placebo | \|z\|>2 real | placebo | direction, 95% CI |
|---|---|---|---|---|---|---|
| all items | 4,537 | 1.17 | 0.67 | 13.4% | 4.4% | -0.56 [-1.12,-0.03] |
| **2.02 earnings** | 910 | **1.82** | 0.67 | **28.5%** | 4.0% | -0.35 [-1.14,+0.36] |
| all but 2.02 | 3,627 | 1.01 | 0.67 | 9.6% | 4.5% | -0.66 [-1.44,+0.01] |

**For in-session earnings filings the market has usually already moved at the
open, before the 8-K exists.** Nearly a third of those opening bars clear two
standard deviations against 4% in placebo windows. The magnitude evidence is
overwhelming; the *direction* evidence is weak (pooled CI barely excludes zero,
and for 2.02 it includes zero), so what the label detects after the filing is not
cleanly the same news continuing, nor cleanly its reversal.

This matters out of proportion to the event count: **2.02 supplies 213 of the 595
detected impacts (36%)**, and it is the item whose clock is most clearly wrong.

Direction by item shows the pooled bar -1 effect (+0.55) is **7.01 Reg FD**, not
earnings: 7.01 n=125, bar -1 **+1.22 [+0.48,+2.04]**; 2.02 n=212, bar -1 +0.23
[-0.25,+0.70]. Bar -1 contains t0, so for Reg FD the reaction begins within
minutes of acceptance -- inside the bar the label deliberately discards.

**Contamination by a later filing**, which the hand-audit caught first (EME's
"impact at bar 4" is the next morning's opening gap, most likely the following
day's earnings, not the 5.02 officer filing):

| | |
|---|---|
| window contains a later 8-K from the same filer | 1,468 of 5,725 (25.6%) |
| detected impact at or after that later filing | 57 of 595 (9.6%) |

By item the detected-and-contaminated share is worst exactly where the audit found
it: **5.02 18 of 57 (32%)**, 8.01 12 of 96, 7.01 15 of 125, 1.01 5 of 52, 2.02 4 of
213. Phase 2e (overlapping events) was specified in the brief and never built.

**Filer type.** SEC `entityType` marks 102 events (1.8%) as non-operating, mostly
closed-end funds, with a low 3.9% exit rate. It does **not** catch USO, the oil
ETF the audit turned up, which is typed "operating" with SIC "Commodity Contracts
Brokers & Dealers" -- its 35-bar "impact" is the October 2024 oil rally. Small in
count; SIC is the field that would catch it, not entityType.

**What the audit changes.** The label faithfully records where the path leaves the
band. What it cannot do is guarantee the path is the filing's own reaction. Three
identified defects, in order of how much of the detected sample they touch:

1. the clock starts after the information for in-session earnings (36% of detections),
2. a later filing's reaction is attributed to the earlier one (9.6% of detections),
3. non-operating filers whose abnormal return is a commodity (~2% of events).

None of this invalidates the labelling code; all of it bears on what the timing
result of +0.128 is measuring.

**Minor:** the audit's text table truncates its label column at 24 characters, so
USO's "impact detected at bar 35" printed as "bar 3". The figure is correct.

### Step 3 - Cleaning the sample: detection firms up, the timing signal does not survive

Three rules from the hand-audit, applied where labels are made (SPEC decision 15):
censor an event at the bar before a later filing's first bar; drop it if the
session's opening bar, wholly before t0, had already moved more than 2 sd; drop
filers that are not operating companies (including SIC 6221 commodity pools).

| | before cleaning | after |
|---|---|---|
| in-session events | 5,725 | 4,921 |
| tickers | 1,508 | 1,381 |
| detected impacts | 595 (10.4%) | 399 (8.1%) |
| dropped: market moved at the open, before t0 | - | 594 |
| dropped: not an operating company | - | 305 |
| kept, censored early by a later filing | - | 1,304 |

**A model bug the first rule exposed.** The mixture-cure likelihood scored every
censored event with survival through the full horizon -- harmless while all
censoring was at H, wrong the moment it is not. An event cut off at bar 2 was
counted as strong evidence that it never resolves. Regression test: with 60% of
windows ended early, the old code fitted **pi = 0.308 against a true 0.5**. Each
event is now scored at its own last bar, which reduces to the old code at H.

**Walk-forward on the cleaned sample** (same protocol, five purged folds):

| fold | test from | C item | C hazard | C cure | C shuffled | cure EM |
|---|---|---|---|---|---|---|
| 0 | 2024-12-31 | 0.6153 | 0.6264 | 0.6353 | 0.4370 | converged, pi 0.095 |
| 1 | 2025-04-29 | 0.5845 | 0.6181 | 0.6189 | 0.5483 | converged, pi 0.095 |
| 2 | 2025-08-15 | 0.6500 | 0.6312 | 0.6718 | 0.5775 | **not converged**, pi 0.226 |
| 3 | 2025-12-22 | 0.6464 | 0.6702 | 0.7120 | 0.5040 | **not converged**, pi 0.318 |
| 4 | 2026-05-04 | 0.6603 | 0.7303 | 0.6998 | 0.5056 | **not converged**, pi 0.372 |
| **mean** | | **0.6313** | **0.6553** | **0.6676** | **0.5145** | |

**Detection is now established.** Mixture-cure beats the clean item baseline in
**5 of 5** folds, +0.0363, paired **t = 4.42, p = 0.012** -- the first time any model
in this project has significantly beaten the baseline. The plain hazard model:
+0.0239, 4 of 5, p = 0.17. The null still collapses (0.51). Cleaning raised every
C-index, baseline included: removing volatile-open days, funds and misattributed
impacts made "will this filing move the price" more predictable, not less.

**The timing signal does not survive.** 270 resolved out-of-sample events on 180
days:

| model | rho | 95% CI (days) | permutation p |
|---|---|---|---|
| mixture-cure, timing part | +0.0815 | [-0.043, +0.208] | 0.176 |
| plain hazard | -0.0311 | [-0.162, +0.091] | 0.626 |

**Artifact or lost power?** Both, and they can be separated. Holding the
*pre-cleaning* model's predictions fixed and splitting the 410 events the +0.128
came from by what cleaning did to each:

| subset | n | rho, pre-cleaning model |
|---|---|---|
| all (the original result) | 410 | **+0.128** [+0.011, +0.234] |
| dropped by cleaning | 112 | +0.012 |
| re-censored by a later filing | 30 | +0.132 |
| **survived unchanged** | 268 | **+0.080** [-0.050, +0.216] |

On the surviving events the old model scores +0.080, the same as the cleaned model's
+0.082 -- so cleaning did not destroy a signal. But the pooled +0.128 exceeded
**both** of its main parts, which can only happen when the parts differ
systematically: contaminated events resolve faster, and the model could tell them
apart from clean ones. **About a third of the original correlation was that
between-group gap -- contamination structure, not latency.** What remains, ~+0.08,
is unconfirmed under either model. Detecting it at 80% power needs **~1,224
resolved events**, three times the whole cleaned sample's 399.

**CORRECTION to Phase 5 step 1.** "Timing is weakly predictable after all" does
not survive cleaning. The honest statement: any per-event timing signal is at most
small (~0.08), undetectable at this sample size. All five folds point positive
(+0.022, +0.139, +0.056, +0.048, +0.176) -- suggestive, not evidence, and three of
those five come from unconverged fits.

**Identification got worse, as it should have.** EM stopped converging in folds 2-4
after 1,000 iterations, pi drifting to 0.23-0.37 against 0.095 in folds 0-1. An
event censored early by a later filing says little about whether it would ever
resolve, so the ridge between "never resolves" and "resolves slowly" flattens
further. That is the correct censoring doing its job, not a bug -- but it means the
timing predictions in three folds come from fits that had not settled.

### Step 4 - Detection, scored properly: it ranks, its probabilities barely beat the baseline, and the clock is back

The same five purged folds, now scored with metrics that respect censoring
(`eval/metrics.py`) instead of the C-index alone. `eval/walkforward.py` saves each
fold's out-of-sample survival curves and coefficients to Parquet, so evaluation
never refits. **Reproduction gate passed:** the saved predictions give the
committed C-indices for all three models to four decimals, and curves rebuilt from
the saved coefficients match the fitted ones exactly.

**The metrics.** AUC(t) (Uno et al. 2007): the chance an event resolved by bar t is
ranked above one known unresolved through t. Brier score (Graf et al. 1999): squared
error of the predicted probability, averaged over bars 0-35 as the integrated Brier
score (IBS). Both weight each event by 1 / P(still being watched) so that events cut
off early are stood in for by comparable ones. Testing them turned up two problems:

1. **Censoring depends on item type.** A later filing cuts off 32% of Item 7.01
   events and 29% of 8.01s, against 16% of earnings, and item type also predicts
   resolution. The weights are now estimated within each primary item (Gerds &
   Schumacher 2006). In simulation a single pooled censoring curve missed by
   0.006-0.007 and per-group curves by at most 0.001. On the real data the choice
   moves AUC(35) by about 0.005 and changes no conclusion.
2. **An estimator bias of my own.** The censoring curve counted an event that
   resolved in bar v as still at risk of being cut off in bar v -- the usual
   reverse-KM default. Whether its window would have ended there is unknowable.
   Across 8 seeds that biased every Brier score low by 0.0005-0.0019, three to six
   seed-standard-deviations; excluding those events removes it. A hand-computed test
   pins the corrected value (2/3 where the old rule gave 3/4).

**Results, mean over the five folds** (weights by item; BSS = share of the
no-covariate Brier error removed):

| model | AUC bar 0 | AUC bar 6 | AUC bar 13 | AUC bar 35 | IBS | BSS |
|---|---|---|---|---|---|---|
| Kaplan-Meier, no covariates | 0.500 | 0.500 | 0.500 | 0.500 | 0.06644 | - |
| item Kaplan-Meier | 0.633 | 0.652 | 0.634 | 0.646 | 0.06477 | 2.3% |
| discrete hazard | 0.638 | 0.672 | 0.670 | 0.664 | 0.06442 | 2.6% |
| mixture-cure | 0.674 | 0.684 | **0.685** | 0.676 | 0.06423 | 2.8% |

Mixture-cure against the item baseline, paired over folds:

| | difference | folds better | p | 95% CI, days resampled |
|---|---|---|---|---|
| AUC bar 0 | +0.041 | 5/5 | 0.054 | |
| AUC bar 6 | +0.031 | 4/5 | 0.18 | [-0.010, +0.069] |
| AUC bar 13 | **+0.051** | **5/5** | **0.001** | |
| AUC bar 35 | +0.031 | 3/5 | 0.14 | [-0.010, +0.070] |
| IBS | -0.00054 | 3/5 | 0.37 | [-0.0016, +0.0005] |

The four bars were fixed before scoring (they match the hazard buckets). Only AUC
at bar 13 survives a Bonferroni correction over the ten model-by-metric tests. It
is also where the deconvolution put the edge of the signal: essentially all impact
arrives within two sessions, so crossings in bars 14-35 are mostly noise and dilute
AUC(35).

**What that means.** The model *ranks* filings by their chance of showing an
impact within two sessions better than item type alone. Its *probabilities* are no
more accurate than the item baseline's. The Brier score is dominated by the base
rate, and the base rate moves between periods: in fold 1 the observed rate was 5.1%
against about 10% predicted by every model, and all of them, baseline included,
lost to the no-covariate curve there. Pooled calibration is fine: deciles track the
diagonal, top decile 0.228 predicted vs 0.217 observed.

**Slices** (AUC at bar 35, risk ranked within fold):

| slice | resolve rate | AUC cure | 95% CI |
|---|---|---|---|
| within 2.02 / 7.01 / 8.01 / 5.02 | 3-16% | 0.61-0.65 | 0.50-0.80 |
| liquidity: high / mid / low | 7.4 / 7.9 / 9.0% | 0.73 / 0.75 / **0.58** | low: [0.51, 0.65] |
| volatility: low / mid / high | 6.4 / 7.9 / 10.0% | 0.76 / 0.72 / **0.59** | high: [0.52, 0.66] |
| filed 9:30-10:30 / 10:30-14:00 / 14:00-16:00 | **12.3 / 8.2 / 4.2%** | 0.67 / 0.65 / 0.59 | |
| Mon-Thu / Friday | 8.8 / 5.5% | 0.67 / 0.64 | |
| same-day events in sample: 1-5 / 6-15 / >15 | 8.6 / 8.1 / 7.9% | 0.78 / 0.66 / 0.72 | |

Within one item type, where the baseline is a constant, the model still ranks at
0.61-0.65, so the other features carry information. The illiquid and most volatile
names resolve *most* often yet are ranked worst. My hypothesis: their fat tails
make more band crossings noise. The test is the placebo exit rate by liquidity
tercile, not yet run. Filings in the last two hours resolve at 4.2%, below the
band's 5% false-exit rate, so on average they show no detectable impact at all. The
congestion slice is flat, with a weak proxy (events per day in this sample, not the
whole market), so it says nothing for or against Hirshleifer, Lim & Teoh (2009).

**What drives it.** Permutation importance, as the drop in AUC(35) when a feature is
shuffled in the test fold: filing items +0.099 (Item 2.02 alone +0.096); liquidity,
volume and volatility together +0.040; hour of day +0.030 (5/5 folds); Friday
+0.016; everything else near zero. The hazard model agrees.

The mixture-cure coefficients cannot be read. Between the converged folds (0-1) and
the unconverged ones (2-4) they flip sign: Item 2.02 +0.50, +0.38 then -0.06, -0.30,
-0.43; Friday -0.26, -0.22 then +0.30, +0.31, +0.32. The unconverged fits slid along
the ridge and moved effects from "whether" into "when". Their predicted curves are
still good -- the data pin S(t), not its split -- but the signs are read from the
plain hazard model, which converges every time:

| feature | sign, 5 folds | literature |
|---|---|---|
| Item 2.02 | + in 5/5 | earnings announcements move prices (Beaver 1968; Ball & Brown 1968) -- consistent |
| Friday | - in 5/5 | weaker immediate response to Friday announcements (DellaVigna & Pollet 2009) -- same direction, but theirs is earnings and immediate-vs-delayed; ours is all 8-Ks over five sessions |
| hour of day | - in 5/5 | no behavioural prior; see the reading below |
| abnormal volume | + in 5/5 | attention (Barber & Odean 2008 use it as a proxy) -- or stale news; see below |
| log dollar volume | + in 5/5, small | Hong, Lim & Stein (2000) is a claim about *timing*, which is not detectable here |

**Reading the 20 worst predictions** against their filings and prices.

*Resolved, but ranked least likely (10):*
- **Real, large, invisible to the features (5).** The item types are not tracked:
  - POWW completed a business sale (2.01) and rallied 27%;
  - TAIT voluntarily delisted (3.01) and fell 44% at Monday's open;
  - SKYE signed a merger (5.01, eight items in all);
  - OESX got a listing notice (3.01);
  - ACON terminated an at-the-market offering (1.02).

  Four were filed on Friday afternoons, so the Friday and late-hour priors pushed
  them down.
- **Real collapse after a reverse split (1).** AEON, 1-for-72. A trading halt
  removed a day of bars, so its "bar 0" is two days after the filing.
- **Data artifact (1).** IDAI: a 1-for-15 reverse split that Yahoo never adjusted.
  Price x14.5 while share volume fell /19 in one day, in the daily and the hourly
  series alike, recorded as a +1,425% impact.
- **Somebody else's news (2).**
  - BGLC: +263% a week after a CFO appointment, on 400x volume.
  - TZOO: +27% at the open three days after an option grant, on 58x volume; the
    next 8-K arrived at 11:58 that day.
- **Noise (1).** CSX moved +2% on an executive departure, a plausible false exit.

*Watched all 35 bars, never resolved, but ranked most likely (10):* **8 are stale
news.** The press release came out before the filing:
- the evening before (FCF, AMST, RRC);
- five days before (CPSH);
- before the open that day (NVR, INM, MAIN, TTD).

The reaction sat in the opening bar, before bar 0, so "no impact" is the correct
label and the model's confidence is misplaced. The other 2 (TNON, ACON) are
microcaps with 28-38% daily volatility, where the band is too wide to cross.

**So the clock is back.** The model's second-strongest signal, hour of day, is at
least partly a measure of how stale t0 is. A first-hour filing is often the formal
copy of a morning press release. After it, the price either keeps moving (detected)
or has finished by the open (a false alarm). Decision 15's opening-bar check
cannot see this, because a first-hour filing shares the opening bar. High pre-event
volume behaves the same way: in CPSH, INM, AMST and TNON it came from news released
days before the filing.

**Data checks the reading prompted** (scans over all 4,921 events):
- **Unadjusted splits.** An unadjusted split leaves dollar volume flat while price
  and share volume move by the same big factor. One clear case (IDAI), plus three
  resolved labels on ambiguous steps -- TAIT is one, and its filing confirms a real
  crash. Too rare to move the aggregates; a guard at label time would catch the
  clear ones.
- **Missing hourly bars.** 11.7% of label windows span more than six sessions
  because untraded hours have no bar. They resolve at 3.8% vs 8.7%. Bars are
  counted by position, so in those windows "bar n" is later than n trading hours.
  That matters for timing more than for detection.
- **Later filings in the same session.** 21 of the 399 resolutions share a session
  with a later 8-K. 13 are fine by design: sibling filings minutes apart, or later
  filings after the close. 6-8 (~2%) are plausibly the later filing's news credited
  to the earlier one:
  - its press release went out before the 8-K (TZOO, MGEE, MNTS);
  - or the same-first-bar rule let a 15:45 filing share bar 0 with a pre-market
    filing the next morning, 17 hours apart (ABAT, DBGI).

**What would make these conclusions wrong.**
- The weights assume that within an item type, being cut off is unrelated to the
  outcome. A company that files *because* its price moved breaks that, in an
  unknown direction.
- About 2-3% of resolved labels are questionable, concentrated among the
  surprises.
- Part of the ranking skill is predicting whether stale news is still moving,
  which is not the filing's own impact.

**CORRECTION to step 3's headline.** "Detection is now established" holds as ranking
(C-index; AUC within two sessions, 5/5 folds). It does not hold for probabilities,
which are no better than the item baseline's, and part of the ranking rests on
filing time. The precise claim: *which in-session filings will show an impact within
two sessions can be ranked better than by item type alone.*

### Step 5 - Closing the timestamp gap: the news, not the filing

Step 4's reading showed that 8 of the 10 most confident false alarms were stale news:
the press release had gone out before the 8-K, either on an earlier day or before
the open. Decision 15's opening-bar check could not see either case. It skips
first-hour filings, and it knows nothing of dates. Two rules close the gap, both
applied where labels are made (SPEC decision 15, extended).

**1. The overnight gap, for first-hour filings.** A 09:45 filing shares the opening
bar with the market's first hour, so that bar cannot be checked. The overnight gap
-- previous close to the day's first trade -- lies wholly before t0, and it is
exactly where a pre-market press release shows. It gets its own market model
(stock gaps on SPY gaps over the estimation window), so a market-wide gap is not
held against the event. Days without a 09:30 bar are not checked, because a thin
stock's first trade can come after t0. Calibrated against 1,093 placebo mornings --
09:45 on a random morning of the same stock, clear of any 8-K:

| \|abnormal gap\| > 2 sd | trips | resolved when it trips | otherwise |
|---|---|---|---|
| placebo mornings | **3.9%** | | |
| first-hour filings, all | 18.8% | 34.5% | 7.8% |
| first-hour earnings | **36.9%** | 42.3% | 14.2% |

The placebo rate matches the opening-bar check's 4.0-4.4%, so the chance of
dropping an event by luck stays level through the day. The last two columns are
the finding: **a first-hour filing whose price had already gapped resolved four to
five times as often** -- much of the first hour's "detected impact" was the
morning's news continuing.

**2. A press release from an earlier day.** The 8-K usually says when its news went
out, in near-standard wording: "On January 27, 2026, the Company issued a press
release ...". `edgar/releases.py` reads the primary document (one request per
filing, cached). It takes only dates tied to a public disclosure: a press, news or
earnings release; "announced", "reported" or "released"; a conference call or
webcast. It ignores dates more than a week old, because a furnished release reaches
EDGAR within four business days, so an older date is a reference to earlier news. An
event is dropped if the latest such date is before t0's day.

Validated on all 4,921 events before rebuilding:

| | |
|---|---|
| release date found | 2.02: 94%; 7.01: 53%; 8.01: 56%; 1.01, 5.02 and others: 28-36% |
| flagged stale | 635 events (12.9%), the same share in the first hour and later |
| agreement with EDGAR's cover-page date, pure earnings filings | 687 of 717 (95.8%) |
| stale events resolving | 5.7%, vs 8.5% for the rest |

For a pure 2.02 filing the cover page's "date of earliest event" is the
announcement date itself, so it is an independent check. The disagreements, read
one by one:
- **Parser misses (11).** Late filers outside the one-week window, and wording
  like "On the same date, ...".
- **Parser "false alarms" (19).** The cover page's fault, not the parser's: GLPI,
  PEBO and others put the filing date on the cover while their own text says the
  release or the call was earlier.

A random 20 of the stale calls all read as genuine earlier-day disclosures.

**Two parser errors found by that check, fixed before the rebuild:**
- ABBV's July guidance update cites "the guidance it announced on April 25", and
  SJT's filing mistypes its release year. This is why dates more than a week old
  are ignored.
- Filings that furnish a *conference call* transcript -- "On May 2, 2025, SB
  Financial Group hosted a conference call and webcast" -- were missed. A call is
  itself a public disclosure, so calls and webcasts now count.

**The rebuild.** Both rules applied where labels are made; nothing else changed.

| | before | after |
|---|---|---|
| in-session events | 4,921 | **4,105** (1,274 tickers) |
| detected impacts | 399 (8.1%) | **297 (7.2%)** |
| dropped: market moved at the open, before t0 | 594 | 806 (+212 from the gap) |
| dropped: news out on an earlier day | - | 604 |
| kept, censored early by a later filing | 1,304 | 1,096 |

The counts reconcile exactly (4,921 - 212 - 604 = 4,105). **A quarter of the impacts
the step-3 cleaning had left (102 of 399) were news that reached the market before
the filing.** Across both rounds of cleaning, detected impacts fell from 595 to 297.

**The project's answer, re-checked on the final sample.** The Phase 2 deconvolution
(57% of in-session impact in the first hour, the rest within two sessions) ran
before any cleaning, against one pooled set of random placebo windows. Redone with
the two improvements the later work called for:
- placebos matched per event (same stock, same bar of the day, clear of every 8-K,
  put through the same moved-before-t0 check);
- the observed exit distribution taken as 1 - Kaplan-Meier, so events cut off by a
  later filing count only for the bars they were watched. The mixture identity
  holds for cumulative incidence, so the bin masses feed the same `deconvolve`.

| signal share | Phase 2 | new method, before the fix | **final** | after 10:30 | 09:30-10:30 |
|---|---|---|---|---|---|
| bar 0 | 57.0% | 50.4% | **55.3%** [46.2, 65.4] | 60.3% | 39.4% [22.3, 56.9] |
| bars 1-6 | 34.8% | 39.5% | **38.1%** | 34.6% | 49.4% |
| bars 7-13 | 8.2% | 10.1% | **6.6%** [0, 13.4] | 5.2% | 11.2% |
| bars 14+ | 0.0% | 0.0% | **0.0%** [0, 0] | 0.0% | 0.0% |
| p (share of exits that are signal) | 55.8% | 59.7% | **49.8%** | 47.8% | 57.2% |

**The answer holds.** About half of an in-session filing's impact shows in the
first counted hour, most of the rest within the next six trading hours, and none
after two sessions. First-hour filings stay slower even after the fix, but on 787
events their intervals are too wide to separate them from the rest.

**A misfit worth recording.** The clipped negative mass rose from 0.024 to 0.160,
because real events exit late *less* often than the placebo null implies:

| exits in bars 14-35 | |
|---|---|
| real events, Kaplan-Meier | 0.90% |
| real events watched all 35 bars | 0.98% |
| matched placebo windows | 1.50% |

Censoring is not the cause, since fully watched events show the same deficit. The
quiet stretches after real filings are simply calmer than placebo stretches, so the
placebo rate F overstates real events' noise, and p = (R - F)/R understates the
signal share. Pinning p instead so that the late bin holds no signal gives p of
about 0.70 and a split of 50 / 41 / 9 / 0 -- the same answer. **Between a third and
a half of detected in-session impacts are noise**, and the timing split does not
depend on which.

**The models, refitted on the final sample.** Same protocol: five purged folds,
2,865 out-of-sample events, 199 resolved.

| fold | test from | n / resolved | C item | C hazard | C cure | C shuffled | cure EM |
|---|---|---|---|---|---|---|---|
| 0 | 2025-01-03 | 569 / 44 | 0.6037 | 0.6439 | 0.6385 | 0.5099 | not converged |
| 1 | 2025-04-28 | 573 / 26 | 0.6334 | 0.6038 | 0.6075 | 0.4586 | converged, 50 iters |
| 2 | 2025-08-13 | 579 / 45 | 0.6342 | 0.5915 | 0.6361 | 0.5084 | converged, 971 |
| 3 | 2025-12-17 | 577 / 48 | 0.6472 | 0.6914 | 0.6680 | 0.4432 | converged, 918 |
| 4 | 2026-04-30 | 567 / 36 | 0.6618 | 0.7207 | 0.7096 | 0.6336 | not converged |
| **mean** | | | **0.6361** | **0.6503** | **0.6519** | **0.5107** | |

Mixture-cure vs the item baseline: +0.0159, better in 4/5 folds, **p = 0.29**
(it was +0.0363, p = 0.012). The time-dependent metrics agree, fold means:

| | AUC bar 0 | bar 6 | bar 13 | bar 35 | IBS | BSS |
|---|---|---|---|---|---|---|
| item KM | 0.630 | 0.657 | 0.652 | 0.636 | 0.05843 | 2.3% |
| hazard | 0.661 | 0.668 | 0.669 | 0.656 | 0.05883 | 1.4% |
| mixture-cure | 0.697 | 0.672 | 0.673 | 0.651 | 0.05866 | 1.6% |

None of the ten model-vs-baseline tests is significant. The best is AUC at bar 0,
+0.066, 4/5, p = 0.17, and every day-resampled interval includes zero. On the Brier
score both models are now slightly *worse* than the item baseline. The null test
still collapses (0.511), though one fold's shuffled model scores 0.63: with 26-48
resolved events per test fold, a single fold's C moves by +-0.08 on chance alone.

**CORRECTION to steps 3 and 4: detection beyond filing type does not survive the
fix.** Before it, the features beat item type on C (p = 0.012) and on AUC within two
sessions (+0.051, p = 0.001). With the clock right they add +0.016 of C (p = 0.29)
and nothing to probability accuracy. **The model's edge was largely learning to
spot stale news:**
- Hour of day, the second-strongest driver (+0.030 AUC when shuffled), is now
  +0.003.
- The first hour's resolution rate falls from 12.3% to 8.4%, the same as midday
  (8.3%).
- None of the ten most confident false alarms is an earlier-day release any more.

What survives, with signs from the plain hazard model, which converges in every
fold:
- **Filing type.** Shuffling it costs 0.09-0.10 AUC, and Item 2.02 is positive in
  5/5 folds. Earnings resolve two to three times as often as anything else.
- **Friday.** Negative in 5/5, resolving 4.2% vs 8.0%, importance +0.03 in 5/5 --
  the DellaVigna-Pollet direction.
- **Abnormal pre-event volume.** Positive in 5/5, +0.018.
- **Liquidity and volatility shape detectability.** AUC is 0.70-0.72 for liquid,
  calm names and 0.57 for illiquid, volatile ones, even though the latter resolve
  most often.

The mixture-cure's split into "whether" and "when" is again unreadable. Its
converged folds changed (0 and 4 not converged now, 1-3 converged), and its
cure-part coefficients flip sign between folds as before.

**Timing, on the final sample.** 199 resolved events on 146 days:

| model | rho | 95% CI (days) | permutation p |
|---|---|---|---|
| mixture-cure, timing part | +0.154 | [+0.002, +0.291] | 0.034 |
| plain hazard | +0.035 | [-0.112, +0.174] | 0.64 |

Per fold: +0.218 (not converged), +0.212, -0.075, +0.108, +0.387 (not converged).
**On the three converged fits alone it is +0.059.** As in step 3, the two strongest
folds are the two unsettled ones. This is the fourth look at this number (+0.099,
+0.128, +0.082, now +0.154). Every estimate has been positive, none robust, and four
looks at a borderline p-value are not evidence. **Timing remains not detectably
predictable.** Detecting rho = 0.15 at 80% power needs ~330 resolved events; this
sample has 199.

**The ten most confident false alarms, read again.** None is an earlier-day release
(it was 4 of 10). What is left is what the rules cannot reach:
- **5 same-day releases whose news was out before t0.** HFWA, UONE and WINA
  released earnings that morning and the open was quiet. MRBK's release went out
  about 30 minutes before the 8-K, inside the bar no check sees. INM moved in the
  first minutes of trading.
- **2 stale offerings the filing does not date.** CPSH and RANI.
- **3 volatile microcaps with high pre-event volume.** TNON, SLE, AUMN.

**Still open.** A same-day pre-market release with a quiet open; a release inside
the hour before the filing; a later filing's pre-filing news (~2% of impacts); stale
news the filing does not date. All four need the release's own timestamp, which a
newswire has and EDGAR does not.

## Publication - the repository goes to GitHub

**The contact email came out before the first push.** The repository is public, and
the SEC User-Agent had put a personal address into `config/config.yaml`, and so into
every commit. All 42 commits were rewritten: a placeholder in the config, the GitHub
no-reply address as author. Names, dates, messages and every other line are
unchanged (checked commit by commit), but **every commit hash changed**.

**The address now comes from the `SEC_USER_AGENT` environment variable.**
`config.yaml` holds `"${SEC_USER_AGENT}"` and `EdgarClient` expands it. If it is not
set the client refuses to start, even for a run served entirely from the cache,
rather than send the SEC a made-up contact. The test reads the real config file, so
pasting an address back into it fails.

**Name.** The GitHub repository is `filing-impact-latency`. The local folder
(`market_delay_predict`) and the Python package (`event_latency`) keep their names.
