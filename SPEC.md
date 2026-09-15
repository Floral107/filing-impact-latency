# SPEC — Event → Price-Impact Latency Model

**Status:** Phases 0-4 complete, Phase 5 (evaluation) in progress. Running log in [NOTES.md](NOTES.md).

**Problem.** For a US-listed stock, an information event arrives at `t0`. Predict the
**latency**: how long after `t0` the abnormal price move materialises. Output is a
distribution over elapsed time — not direction, not magnitude.

---

## Architecture

```mermaid
flowchart TB
    subgraph SRC["1 · Event sources (pluggable interface)"]
        direction LR
        E1["<b>EDGAR</b><br/>8-K Item 2.02<br/>t0 = acceptanceDateTime<br/><i>v0 — populated</i>"]
        E2["<b>News feed</b><br/>S&amp;P Global<br/><i>v1 — slot reserved</i>"]
    end

    E1 --> EV["<b>events</b><br/>(cik, ticker, t0, form, item)"]
    E2 -.-> EV

    UNI["<b>2 · Universe filter</b><br/>market cap band · $ volume · price<br/><i>all config parameters</i>"] --> EV

    EV --> LBL
    PX["<b>3 · Prices</b><br/>daily adjusted bars<br/>+ market index"] --> MM

    subgraph LBL["4 · Label construction — the core"]
        direction TB
        MM["<b>Market model</b><br/>fit α,β on [-250,-30]<br/>AR = r - (α + β·r_mkt)"]
        MM --> CAR["<b>CAR(0,τ)</b>"]
        MM --> BAND["<b>Noise band σᵢ(τ)</b><br/>bootstrapped from<br/>pre-event CARs"]
        BAND --> CAL["<b>Calibrate k</b><br/>simulate null paths →<br/>k s.t. false-exit rate = 5%"]
        CAR --> EXIT{"first τ where<br/>|CAR| ≥ k·σᵢ(τ)<br/>within H?"}
        CAL --> EXIT
        EXIT -->|yes| OBS["<b>(τ hours, observed=1)</b>"]
        EXIT -->|no| CEN["<b>(H hours, observed=0)</b><br/><i>= the no-impact class</i>"]
    end

    OBS --> DS
    CEN --> DS

    FEAT["<b>5 · Features</b><br/>event · firm · market state · pre-event<br/>⛔ hard assertion: source_ts &lt; t0"] --> DS

    DS["<b>dataset</b><br/>(X, duration, observed)"] --> MOD

    subgraph MOD["6 · Models"]
        direction LR
        M0["baselines<br/><i>medians</i>"] --> M1["discrete-time<br/>hazard"] --> M2["Cox / AFT"] --> M3["GBM survival"]
    end

    MOD --> EVAL["<b>7 · Evaluation</b><br/>walk-forward split · C-index · IBS<br/>calibration · <b>null test</b>"]

    KM["<b>Kaplan–Meier gate</b><br/>does S(H) plateau &gt;&gt; 0?"] -.->|"yes → cure fraction<br/>two-stage returns"| MOD
    DS --> KM

    style LBL fill:#fff4e6,stroke:#d97706,stroke-width:2px
    style FEAT fill:#fee,stroke:#c00
    style CEN fill:#eef2ff
    style EVAL fill:#f0fdf4
```

---

## Locked decisions

| # | Decision | Value | Rationale (one line) |
|---|---|---|---|
| 1 | **Event sources** | Two-source interface. v1 uses **all material 8-K items** — excluding 9.01 (an attachment marker, not an event) and 5.07 (shareholder votes, no price impact). | No item beats 2.02 for in-session impact (all 1.5–2.1x lift), so the union is the only way to reach a usable sample: ~1,130 observed latencies vs ~11,500 censored. |
| 1b | **Second source** | **S&P Global news**, not Yahoo. Slot reserved, built after v0. | Yahoo/`yfinance` `.news` appears to return only recent articles with no historical archive — unusable for a backtest. *To verify in Phase 1.* |
| 2 | **Universe** | **Config parameters**, not hardcoded: `min_market_cap`, `max_market_cap`, `min_dollar_volume`, `min_price`. Defaults **$300M–$5B, >$1M/day, >$5**. | Size is a first-class experimental axis (Hong–Lim–Stein); also a feature and an eval breakdown. |
| 3 | **Impact** | Terminal `CAR_H`, **smoothed**: mean of `CAR(0,τ)` over the last 5 days of the window. | Peak \|CAR\| is upward-biased by construction. Smoothing cuts target sd ~√5 for free. |
| 4 | **Latency** | First τ where `\|CAR(0,τ)\| ≥ k·σᵢ(τ)`, with **σᵢ(τ) = σᵢ(1)·√τ** from the pre-event window. **k = 3.34**, calibrated on placebo windows to a 5% false-exit rate over [0,H]. | Absolute band, not `p·\|CAR_H\|` — the relative version can never censor and injects a spurious mid-window signal. Per-stock τ-scaling is *not* estimated: split-half log-corr 0.089 says it is noise, and a pooled constant is what k already is. |
| 5 | **Time unit** | **Elapsed trading hours.** Overnight/weekends do not count. v0 daily bars → durations in multiples of 6.5h. | Storing hours now means v1 intraday refines resolution with no schema change and no relabelling. |
| 6 | **Horizon H** | **20 trading days (130 trading hours).** Sensitivity at {5, 20, 60}. | Noise grows σ√H while impact does not; 20d balances coverage against the noise floor and contamination risk. |
| 7 | **No-impact class** | **Right-censored at H**, plus a **mixture-cure** component. The KM gate has fired: p=55.8% signal means the cure fraction is real and large. | "No impact" and "unresolved" are the same observation, but deconvolution corrects only the *aggregate* distribution — individual labels stay contaminated, so the model must carry per-event impact probability. |
| 8 | **Study period** | **v1 intraday: 2023-10 onwards** (the hourly window, ~50,000 events). Daily: **2015-01-01 – 2026**; 2003–2014 available as a robustness check only. | 2003 is the technical floor (`acceptanceDateTime` is a midnight placeholder before it), but survivorship worsens going back — 85.9% of 2005's 8-K filers are gone vs 46.3% of 2020's. |
| 9 | **Event enumeration** | `full-index/{y}/QTR{q}/**master.idx**`, not `company_tickers.json`. | The ticker file is a snapshot of survivors; 85.9% of 2005 8-K filers are absent from it. |
| 10 | **Price source** | **yfinance**: daily (full history) + **hourly (730-day rolling window)**, split- and dividend-adjusted, cached to Parquet. Alpaca rejected for intraday too. | Alpaca has no data before 2016 on *any* plan, and its free tier serves the `iex` feed (~2.5% of volume), so daily closes are not official closing-auction prices. |
| 11 | **Ticker-reuse guard** | An event is usable only if its ticker has >=250 trading days of history *before* t0. | Delisted tickers get reassigned. "BBBY" today returns 38 bars from 2026 with no error; joining a 2019 event to it prices the wrong company. |

| 12 | **Intraday bars** | **Hourly**, 7 bars/session. Cache accumulates across fetches and rescales on splits. | Yahoo serves 730 days and refuses older ranges; the window slides, so uncached history is lost permanently. |
| 13 | **Intraday noise band** | Per-slot **cumulative variance profile**, not `σ·√n`. | Slot 0 carries the overnight gap (~17.5h of calendar risk in one bar) and the last slot spans 30 min. Bars are not exchangeable. |
| 14 | **Evaluation protocol** | Expanding **walk-forward**, 5 folds after a 30% training block, cut between calendar dates, **10-day purge** before each boundary. Baselines and standardisation fitted on training rows only; uncertainty by **resampling days**. | A single row-position cut split a trading day, let 58 training labels read test-period prices, and via a concatenated baseline scored the item baseline on its own test labels (0.6351 reported vs 0.6253 clean). |

**Sensitivity axes** (Phase 2c): `k` (or target false-exit rate) × `H`. Not `p` — that constant no longer exists.

## Required verifications

1. **Null simulation.** Pure-noise CAR paths at each stock's own σ, through the real labelling code. This is the label's null distribution; every later result is read against it.
2. **Arcsine check.** Time-to-peak-\|CAR\| kept as a *diagnostic only*. If its distribution looks arcsine (U-shaped, mass at both ends), the events are noise.
3. **Literature replication.** Labels must reproduce: continuation-signed drift, stronger in small caps, stronger on Fridays (DellaVigna–Pollet), stronger on congested days (Hirshleifer–Lim–Teoh).
4. **Hand-audit 10 events** end to end, plotted, before any modelling.
5. **Kaplan–Meier gate.** If S(H) plateaus well above 0 there is a cure fraction and the two-stage design returns — decided by evidence, not by argument.

## Deliberately deferred

| Item | Why deferred | Revisit at |
|---|---|---|
| **Press-release vs filing timestamp gap.** For 2.02 the wire release precedes the 8-K, so `acceptanceDateTime` ≠ information time. Biases latency toward zero. Candidate fix: parse the timestamp in EX-99.1. | Architecture-neutral; needs real filings to size the problem. | Phase 1 |
| News source integration | v0 must work on one clean source first | after v0 |
| Intraday bars; Alpaca free tier is IEX-only (~2-3% of volume) | Unknown whether IEX coverage is adequate for mid-caps | v1 |
| Fama-French 3/5-factor vs single-factor market model | Only matters if residuals show factor structure | Phase 2a |
| Changepoint labels (PELT / BOCPD) | Third view; only if the primary label survives | Phase 2c |
| Mixture-cure survival model | Conditional on the KM gate | Phase 4 |

## Known limitations we cannot fix

**Latency is only observable when the market is open at `t0`.** Step 5, hourly
bars: for filings arriving outside trading hours (85%+ of Item 2.02), 75.5% of
detected impact lands in the first tradeable bar — the opening auction — because
that is the first moment the market *can* react. Latency there is not zero, it is
unobservable. For in-session filings, only 40% resolve immediately and 60% resolve
later in the same session, median ~2 hours. **The measurable population is the
in-session subsample**, ~4.9% of Item 2.02 events (~2,457 in the hourly window).
Widening beyond Item 2.02 is the route to a usable sample size.

**Daily resolution cannot answer the research question.** Measured against a
placebo null (step 3): at the calibrated k, **79.8% of detected real events
resolve on day 0**, and the late-resolving tail is mostly noise — real events
exit late at 5.2% versus 3.7% for placebo windows, so only ~29% of "slow" labels
carry signal. The latency label at daily resolution is ~80% zeros with a
noise-dominated tail. A survival model fitted to it would learn *whether there
was a large day-0 move*, which is detection wearing a latency costume — exactly
the Phase 0 failure mode. **Intraday resolution is not a v1 refinement; it is the
only way to measure the target variable.** What v0 can honestly deliver is the
detection stage (real 25.8% vs placebo 5.0% at k=3.34 — a 5x lift) plus this
negative result.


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
[SEC EDGAR filing status](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)

Theory background in Hungarian: [ELMELET.md](ELMELET.md)
