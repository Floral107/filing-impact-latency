# SPEC — Event → Price-Impact Latency Model

**Status:** Phases 0-5 complete, Phase 6 write-up in [REPORT.md](REPORT.md). Running log in [NOTES.md](NOTES.md).
Latest result: an in-session filing's impact arrives fast -- about **half within the first counted hour**, essentially **none after two sessions** (deconvolved against matched placebos). **Whether** a filing moves the price is ranked mainly by its item type (C 0.64); once stale news is removed, the other features add no significant detection skill (+0.016 C, p = 0.29). **When** is not detectably predictable (rho +0.15, carried by unconverged fits; +0.06 on converged ones). Write-up: [REPORT.md](REPORT.md).

**Problem.** For a US-listed stock, an information event arrives at `t0`. Predict the
**latency**: how long after `t0` the abnormal price move materialises. Output is a
distribution over elapsed time — not direction, not magnitude.

---

## Architecture (v1, intraday)

```mermaid
flowchart TB
    subgraph SRC["1 · Event sources (pluggable interface)"]
        direction LR
        E1["<b>EDGAR 8-K</b><br/>all material items<br/>(excl. 9.01, 5.07)<br/>t0 = acceptanceDateTime"]
        E2["<b>News feed</b><br/>S&amp;P Global<br/><i>slot reserved, not built</i>"]
    end

    E1 --> EV["<b>events</b><br/>(cik, ticker, t0, items)<br/><i>in-session only</i>"]
    E2 -.-> EV
    EV --> LBL

    PX["<b>2 · Prices</b><br/>hourly bars, yfinance<br/>SPY as the market"] --> MM

    subgraph LBL["3 · Label construction — the core"]
        direction TB
        MM["<b>Market model</b><br/>fit α,β on sessions [-120,-10]<br/>AR = r - (α + β·r_mkt)"]
        MM --> CAR["<b>CAR(0,n)</b><br/>from the first bar starting after t0"]
        MM --> BAND["<b>Noise band σᵢ(n)</b><br/>per-slot variance profile"]
        BAND --> CAL["<b>k = 3.49</b><br/>placebo windows,<br/>5% false-exit rate"]
        CAR --> EXIT{"first bar where<br/>|CAR| ≥ k·σᵢ(n)<br/>within 35 bars?"}
        CAL --> EXIT
        EXIT -->|yes| OBS["<b>(n bars, observed=1)</b>"]
        EXIT -->|no| CEN["<b>(35 bars, observed=0)</b><br/><i>never resolves, or slow</i>"]
    end

    OBS --> DS
    CEN --> DS

    FEAT["<b>4 · Features</b><br/>item codes · clock · run-up · volume · volatility · liquidity<br/>⛔ read through pit.before, asserted ≤ t0"] --> DS

    DS["<b>dataset</b><br/>5,725 in-session events<br/>595 observed"] --> MOD

    subgraph MOD["5 · Models"]
        direction LR
        M0["baselines<br/><i>Kaplan–Meier, by item</i>"] --> M1["discrete-time<br/>hazard"] --> M2["mixture-cure<br/><i>whether vs when</i>"]
    end

    MOD --> EVAL["<b>6 · Evaluation</b><br/>purged walk-forward · C-index<br/>day-resampled CIs · <b>null test</b>"]

    style LBL fill:#fff4e6,stroke:#d97706,stroke-width:2px
    style FEAT fill:#fee,stroke:#c00
    style CEN fill:#eef2ff
    style EVAL fill:#f0fdf4
```

---

## Locked decisions

Values marked *v0* are the superseded daily-resolution design, kept for the record.

| # | Decision | Value | Rationale (one line) |
|---|---|---|---|
| 1 | **Event sources** | Two-source interface. v1 uses **all material 8-K items**, excluding 9.01 (an attachment marker, not an event) and 5.07 (shareholder votes, no price impact). | Item 2.02 carries the most impact — 17.9% in-session exit rate against 5.2–8.5% for every other item — but alone gives too few resolutions. The union took observed in-session events from 133 to 319 (5,205 tickers) and 595 on the full archive. *Revised: the original rationale, "no item beats 2.02", came from 87 events and was wrong.* |
| 1b | **Second source** | **S&P Global news**, not Yahoo. Slot reserved, never built. | Yahoo/`yfinance` `.news` appears to return only recent articles with no historical archive — unusable for a backtest. |
| 2 | **Universe** | **Every listed ticker with ≥3,000 hourly bars** and enough history for the estimation window. The planned $300M–$5B / >$1M/day / >$5 filter is **not implemented**. | A point-in-time market cap needs shares outstanding from XBRL; `yfinance`'s `marketCap` is today's value, so filtering an older event on it is look-ahead. Size is neither a filter nor an evaluation slice yet. |
| 3 | **Impact** | An event **has impact** if its CAR path leaves the noise band within the horizon; otherwise it is censored. | Replaces the planned smoothed terminal `CAR_H`, which was never used. With an absolute band, "did the path exit" defines impact and "when" defines latency on the same yardstick. |
| 4 | **Latency** | First hourly bar n where `\|CAR(0,n)\| ≥ k·σᵢ(n)`, with σᵢ(n) from the per-slot variance profile (decision 13) and **k = 3.49**, calibrated on placebo windows to a 5% false-exit rate over the horizon. *v0: σᵢ(1)·√τ, k = 3.34.* | Absolute band, not `p·\|CAR_H\|` — the relative version can never censor and injects a spurious mid-window signal. Per-stock τ-scaling measured as noise (split-half log-corr 0.089), so it is not estimated. |
| 5 | **Time unit** | **Hourly bars counted from the first reactable bar** (`duration_bars`). Overnight and weekends do not count. | One bar is one trading hour except the session's last, which is 30 minutes. v1 refined resolution without a schema change, as intended. |
| 6 | **Horizon H** | **35 hourly bars (5 sessions).** *v0: 20 trading days.* | Noise grows with H while impact does not. Deconvolution put no in-session signal beyond ~13 bars (CI 0–8.2%), so five sessions covers it with margin. |
| 7 | **No-impact class** | **Right-censored at H**, plus a **mixture-cure** component. The KM gate fired: S(H) plateaus at 0.906. | "No impact" and "unresolved" are the same observation, but deconvolution corrects only the *aggregate* distribution — individual labels stay contaminated, so the model carries a per-event impact probability. |
| 8 | **Study period** | **v1 intraday: 2023-10 onwards** (the hourly window). *v0 daily: 2015-01-01 – 2026*; 2003–2014 available as a robustness check only. | 2003 is the technical floor (`acceptanceDateTime` is a midnight placeholder before it), but survivorship worsens going back — 85.9% of 2005's 8-K filers are gone vs 46.3% of 2020's. |
| 9 | **Event enumeration** | Discovery via **`company_tickers.json` + the submissions API**. `master.idx` is kept only to *measure* survivorship. | Reversed in Phase 1: `master.idx` is survivorship-free, but delisted companies cannot be priced on any available source, so the universe collapses to survivors at the price join anyway. |
| 10 | **Price source** | **yfinance**: daily (full history) + **hourly (730-day rolling window)**, split- and dividend-adjusted, cached to Parquet. Alpaca rejected. | Alpaca has no data before 2016 on *any* plan, and its free tier serves the `iex` feed (~2.5% of volume), so daily closes are not official closing-auction prices. |
| 11 | **Ticker-reuse guard** | An event needs **120 sessions of hourly history** before its first reactable bar, plus 60 daily sessions for features. *v0: 250 trading days.* | Delisted tickers get reassigned. "BBBY" today returns 38 bars from 2026 with no error; an older event joined to it would price the wrong company. The history requirement rejects that case automatically. |
| 12 | **Intraday bars** | **Hourly**, 7 bars/session. Cache accumulates across fetches and rescales on splits. | Yahoo serves 730 days and refuses older ranges; the window slides, so uncached history is lost permanently. |
| 13 | **Intraday noise band** | Per-slot **cumulative variance profile**, not `σ·√n`. | Slot 0 carries the overnight gap (~17.5h of calendar risk in one bar) and the last slot spans 30 min. Bars are not exchangeable. |
| 14 | **Evaluation protocol** | Expanding **walk-forward**, 5 folds after a 30% training block, cut between calendar dates, **10-day purge** before each boundary. Baselines and standardisation fitted on training rows only; uncertainty by **resampling days**. | A single row-position cut split a trading day, let 58 training labels read test-period prices, and via a concatenated baseline scored the item baseline on its own test labels (0.6351 reported vs 0.6253 clean). |
| 15 | **Sample cleaning** | A later filing from the same company **censors** the event at the bar before its own first bar. An event is **dropped** if the price had already moved more than `quiet_open_z` = 2 sd at the open, before t0 — the session's opening bar for a filing after it, the **overnight gap** for a filing inside it (days with no 09:30 bar unchecked) — or if **its filing says the news went out on an earlier day**: a press release, announcement or conference call dated within the week before t0's day. **Non-operating filers are dropped**, including SIC 6221 commodity pools. | From the hand-audit: 9.6% of detected impacts sat at or after a later filing; 28.5% of in-session earnings opening bars cleared 2 sd against 4.0% in placebo windows; USO's "impact" was the oil price. From the detection audit: 8 of the 10 most confident false alarms were stale news; first-hour earnings gaps clear 2 sd 36.9% of the time against 3.9% on placebo mornings. |
| 16 | **Detection metrics** | Time-dependent AUC (Uno) and integrated Brier score (Graf), weighted by 1/P(still watched) with that probability estimated **within each primary item**; an event resolving in a bar is out of that bar's censoring risk set. Reported next to the C-index, never instead of it. | The C-index only ranks and blends detection with timing. A later filing cuts off 32% of 7.01s against 16% of earnings, so one pooled censoring curve misweights; the reverse-KM tie default biased Brier low by up to 0.002 in simulation. |

**Sensitivity axes:** `k` (or the target false-exit rate) × `H`. *Not yet run for v1.*

## Required verifications

1. **Null simulation.** **Done** — placebo windows at daily and hourly resolution; `k` is calibrated on them.
2. **Arcsine check** on time-to-peak \|CAR\|, as a diagnostic. **Not done.**
3. **Literature replication** — continuation-signed drift, stronger in small caps, on Fridays (DellaVigna–Pollet), on congested days (Hirshleifer–Lim–Teoh). **Partly done, for detection:** hazard signs over 5 folds — Item 2.02 +, Friday − (DellaVigna–Pollet direction), abnormal volume +; congestion slice flat on a weak proxy. The drift and small-cap claims are about timing, which is not detectable here.
4. **Hand-audit 10 events** end to end, plotted. **Done** (Phase 5 step 2), and the 20 worst detection predictions read against their filings (step 4).
5. **Kaplan–Meier gate.** **Done, fired** — S(H) plateaus at 0.906; mixture-cure built.
6. **Null test on the models.** **Done** — labels shuffled within weeks collapse out-of-sample C to 0.511 on the final sample.

## Deliberately deferred

| Item | Why deferred | Revisit at |
|---|---|---|
| **Press-release vs filing timestamp gap.** *Closed by decision 15* for news out on an earlier day and for news that moved the open. Still open: a same-day pre-market release with a quiet open, and a *later* filing's release reaching the market before its own 8-K (~2% of impacts). | Needs the release's own time, which the filing does not carry. | with newswire timestamps |
| **Label data defects**: an unadjusted split recorded as an impact (1 clear case of 4,921); label windows stretched by missing hourly bars (11.7%); a filing accepted after 15:30 sharing its first bar with the next morning's pre-market filing. | Each is rare or bears on timing more than detection. | the next dataset rebuild |
| **Untracked high-impact items** (2.01, 3.01, 5.01, 3.03/5.03) | Half of the ten worst misses were such filings; each item is rare. | with a larger sample |
| High-π basin of the mixture-cure model | The timing result was evaluated only in the low-π basin; the high-π basin fit the full data better. Slow to converge. | Phase 5 |
| Valid standard errors for mixture-cure coefficients | EM passes fractional weights as `freq_weights`, inflating N; needs Louis' method or a refitting bootstrap. | Phase 5 |
| Point-in-time market cap (the universe filter) | Needs XBRL shares outstanding | when size matters |
| Cox / AFT / gradient-boosted survival models | The plain hazard model found no timing signal; separating "whether" from "when" mattered more than flexibility, and 595 resolutions will not support a GBM. | only if the timing signal strengthens |
| News source integration | One clean source first | after v1 |
| Fama-French factors vs the single-factor SPY model | Only matters if residuals show factor structure; untested | Phase 5 |
| Changepoint labels (PELT / BOCPD) | A third view; only if the primary label survives | later |

## Known limitations we cannot fix

**Latency is only observable when the market is open at `t0`.** For filings arriving
outside trading hours — more than 90% of material 8-Ks in the hourly window — the
opening auction is the first moment the market can react, and it takes it: ~73–76%
of detected impact lands in the first tradeable bar. Latency there is unobservable,
not zero. **The measurable population is in-session filings:** after cleaning, 4,105 events
across 1,274 tickers, 297 with detected impact. Deconvolved against matched placebo
windows, about half of their impact is visible in the first counted hour (55%
[46, 65]), most of the rest within the next six trading hours, and essentially none
after two sessions.

**The mixture's components are weakly identified.** The data pin the overall survival
curve (implied S(H) 0.86–0.90 against Kaplan–Meier's 0.899) far more tightly than its
split into "never resolves" and "resolves slowly" (π anywhere from 0.11 to 0.52
across starting values). A single fitted π is one point in a poorly determined
range, and the timing result is conditional on the basin it was fitted in. Correct censoring at later filings made it worse: an event cut off early says little about whether it would ever resolve, and EM stopped converging in three of five walk-forward folds (π drifting to 0.23–0.37).

**Daily resolution cannot answer the research question.** Measured against a
placebo null: at the calibrated k, **79.8% of detected real events resolve on day
0**, and the late-resolving tail is mostly noise — real events exit late at 5.2%
versus 3.7% for placebo windows, so only ~29% of "slow" labels carry signal. A
survival model fitted to that label learns *whether there was a large day-0 move*,
which is detection wearing a latency costume. This is why v1 is intraday.

**The universe is survivors-only.** Neither free source serves delisted price
history: yfinance returns nothing for TWTR, SIVB or FRC. EDGAR enumerates events
without survivorship bias, but we cannot price the companies that died, so the
bias re-enters at the price join rather than the event join. Per Hong, Lim & Stein
(2000) the lost firms are the slow-diffusing ones, so **latency is biased downward
and its variance understated** — the direction that flatters the result. Closing
this needs a paid security master (CRSP, or S&P Global if it carries delisted
history). Until then it is reported, not fixed.

Consequence for the study period: 2003 remains technically reachable, but the
survivorship gap widens the further back we go (85.9% of 2005 8-K filers are gone
vs 46.3% of 2020's). Early years are progressively less representative.

## Refusals (standing)

No feature timestamped after `t0`. No random train/test split. No inferred or filled timestamps.
No censored duration treated as observed. No fix layered on a fix — simplify instead.

## Sources

Bernard & Thomas (JAR 1989, JAE 1990) · [Hong, Lim & Stein 2000](https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00206) ·
[DellaVigna & Pollet 2009](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2009.01447.x) ·
[Hirshleifer, Lim & Teoh 2009](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2009.01501.x) ·
[Cohen, Malloy & Nguyen 2020](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12885) ·
[Loughran & McDonald 2011](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01625.x) ·
López de Prado, *Advances in Financial Machine Learning* (2018), ch. 7 ·
[SEC EDGAR filing status](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)

Theory background in Hungarian: [ELMELET.md](ELMELET.md)
