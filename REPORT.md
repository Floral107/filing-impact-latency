# How long until an 8-K moves the price?

*A research note on event-to-impact latency from SEC filings, hourly prices and survival models — including what did not work.*

**Abstract.** When a company files an 8-K while the market is open, how long does the price take to reflect it? The sample is three years of hourly prices and 4,105 cleaned in-session filings. The timing of detected price moves is deconvolved against placebo windows that had no filing. Of the filings that genuinely move the price:
- about half show it by the end of the first full trading hour after the filing;
- most of the rest within the next six trading hours;
- essentially none after two sessions.

**Whether** a filing moves the price at all is ranked mainly by its type (C = 0.64, earnings first). Nine further features — time of filing, run-ups, volume, volatility, liquidity — add nothing significant once the sample is clean. **Which** filings will be slow is not detectably predictable.

The hardest problem was not the models but the clock:
- half of the raw "impacts" were another filing's news, news already out before the filing, or a fund tracking a commodity;
- an apparently strong detection model was mostly learning to recognise stale news.

---

## 1. The question

A company files a Form 8-K with the SEC at time `t0`. How long afterwards does the stock's abnormal price move materialise? The target is a **distribution over time** — latency — not the move's direction or size.

Three things make this harder than it sounds:

1. **Noise accumulates faster than impact.** On daily data the median earnings announcement moves the price by less than one standard deviation of 20 days' accumulated noise (median |CAR₂₀| = 0.75 noise sd across 887 events). A latency label has to tell "moved because of the news" from "drifted".
2. **The market is usually closed.** About 93% of material 8-Ks arrive outside trading hours, and the opening auction absorbs them at once: 73–76% of detected impact lands in the first tradeable bar. For those events latency is not zero, it is *unobservable*. Only the filings accepted while the market is open — about one in fifteen — carry an observable latency.
3. **The filing is not always the news.** A press release often crosses the newswire before the 8-K is accepted: the evening before, or before the open. The filing's timestamp then starts the clock after the information.

## 2. Data

| | source | detail |
|---|---|---|
| events | SEC EDGAR submissions API | Form 8-K (no amendments); `acceptanceDateTime` converted from UTC to New York time; item codes. *Material* = any item except 9.01 (exhibit list) and 5.07 (shareholder votes). |
| prices | Yahoo Finance via `yfinance` | hourly bars, 7 per session (09:30 … 15:30, the last one 30 minutes); daily bars for features; SPY as the market |
| window | October 2023 – September 2026 | Yahoo serves only the last 730 days of hourly data, so a cache accumulates the archive |
| universe | companies listed today | 7,341 with a cached hourly history; 1,274 contribute to the final sample |

**Survivorship is measured, not fixed.** 85.9% of the companies that filed 8-Ks in 2005 are not in today's ticker list (an upper bound: the count includes non-equity filers). Free sources return no prices for delisted names (TWTR, SIVB, FRC), or return a different company under a reused ticker (BBBY). The firms that vanish are disproportionately small and thinly covered — per Hong, Lim & Stein (2000) the slow-diffusing ones — so **latency here is biased downward**.

## 3. The label

![Ten events from the hand-audit](figures/hand_audit.png)

*Figure 1. The label on ten events: cumulative abnormal return (blue), the noise band (grey), the filing time (orange line), the first counted bar (grey line) and the detected impact (dot). EME's "impact" is the next morning's earnings, and USO's is the oil price. Both defects led to the cleaning rules in Section 4.*

For each event:

- **Abnormal return.** A market model (α, β on SPY) is fitted on hourly returns over sessions −120 to −10. The abnormal return of each bar is its return minus the model's prediction.
- **Noise band.** Hourly bars are not exchangeable: the first bar of a session carries the overnight gap, and the last spans 30 minutes. So the band uses a per-slot variance profile, σ(n)² = Σ var(slot), rather than σ√n.
- **Impact** is the first bar n at which |CAR(0, n)| ≥ k·σ(n), within 35 bars (five sessions). k = 3.49 is **calibrated on placebo windows** — real price paths at times with no filing — to a 5% false-exit rate. On the daily version of this label, the conventional k = 2 would have run a 17.6% false-positive rate.
- **The first counted bar** is the first bar that *starts* at or after `t0`. A bar already underway at `t0` holds pre-filing prices.
- **Censoring.** An event without impact in 35 bars is censored at 35. That means "not detected in the window", not "no impact ever". An event whose company files again inside the window is censored at the bar before the next filing's first bar.

## 4. Cleaning: when the clock is wrong

A label can record exactly where a price path leaves its band and still be wrong about *why* it left. Three checks found four ways the path is not the filing's own reaction:
- a hand-audit of ten events (Figure 1);
- a clock audit against matched placebo windows;
- a reading of the detection model's twenty worst predictions against their filings.

Each finding became a rule, applied where labels are made:

| rule | what it catches | evidence | events |
|---|---|---|---|
| **a later filing censors the event** at the bar before the later filing's first bar | the next filing's news credited to this one (EME) | 9.6% of detected impacts sat at or after a later filing | 1,096 censored early |
| **drop if the price had already moved > 2 sd at the open, before `t0`**: the opening bar for a filing after 10:30, the overnight gap for one in the first hour | a press release before the open, with the 8-K furnished later | opening bar: earnings 28.5% vs placebo 4.0%; overnight gap: earnings 36.9% vs placebo 3.9% | 806 dropped |
| **drop if the filing says its news went out on an earlier day** — a press release, announcement or conference call dated within the prior week | results released after the previous close, furnished the next morning | 8 of the 10 most confident false alarms were stale news; the parser agrees with EDGAR's cover-page date on 96% of pure earnings filings | 604 dropped |
| **drop non-operating filers** (funds; commodity pools by SIC code) | an abnormal return that is really a commodity price (USO) | 1.8% of events | 305 dropped |

The placebo rates matter as much as the real ones. Each price check fires on about 4% of windows with no filing, so an event is dropped by chance at about the same rate whenever it was filed.

The resulting sample:

| stage | events |
|---|---|
| 8-K filings, Oct 2023 – Sep 2026, by companies with an hourly price history | 126,292 |
| no material item (only 9.01 / 5.07) | −7,315 |
| accepted outside trading hours: latency unobservable | −111,179 (93% of material filings) |
| **in-session material filings** | **7,798** |
| not an operating company | −305 |
| too little price history for the market model or the variance profile | −1,978 |
| price had already moved at the open, before `t0` | −806 |
| news went out on an earlier day | −604 |
| **kept** | **4,105** from 1,274 companies |

297 of the 4,105 (7.2%) show a detected impact within 35 bars, and 1,096 are censored early by a later filing. **Across the two rounds of cleaning, detected impacts fell from 595 to 297.** Half of what the raw label called "the filing's impact" was another filing's news, news that had reached the market before the filing, or a fund tracking a commodity.

## 5. Models and evaluation

**Models.**

- **Kaplan–Meier**: no features; the reference curve.
- **Item baseline**: Kaplan–Meier per 8-K item type.
- **Discrete-time hazard model**: survival analysis as a logistic regression on one row per event-bar, with 14 features.
  - Filing: item dummies, number of items, hour, weekday, Friday.
  - Prices before the event: 5- and 20-day run-up, abnormal volume, 20-day volatility, dollar volume.
  - Every price feature passes a point-in-time guard that compares when a bar *completed* with `t0`.
- **Mixture-cure model**: a hazard model that separates *whether* impact ever arrives (a logistic "susceptible" probability π(x)) from *when*, given that it does. Fitted by EM.

**Evaluation protocol.**

- **Splits**: expanding walk-forward with 5 test folds after a 30% training block. Fold boundaries fall between calendar dates, and training events within 10 days of a boundary are purged, because their labels read test-period prices (López de Prado 2018, ch. 7).
- **Uncertainty**: resampling whole trading days, since same-day events share a market.
- **Null test**: labels shuffled within calendar weeks, then refitted.
- **Detection metrics**, alongside Harrell's C-index:
  - time-dependent AUC (Uno et al. 2007) and the Brier score averaged over the window (Graf et al. 1999);
  - both weighted by the inverse probability of still being watched, estimated within each item type (Gerds & Schumacher 2006), because a later filing cuts off Item 7.01 events twice as often as earnings.
- **Latency**: deconvolved against matched placebo windows, `observed = p·signal + (1−p)·null`.

## 6. Results

### 6.1 Latency exists, and lives within two sessions

An individual impact label cannot be trusted: the band lets 5% of windows with no filing "exit" by chance. The *distribution* can be recovered, though. Real exits are a mixture of signal and noise, and the noise component can be measured directly on placebo windows. Each real event gets its own placebo: the same stock, the same bar of the day, clear of every 8-K, and put through the same moved-before-`t0` check. Then

`observed(t) = p · signal(t) + (1 − p) · null(t)`, with `p = (R − F) / R`,

where R is the real exit rate, computed as 1 − Kaplan–Meier so that events cut off by a later filing count only for the bars they were watched, and F is the placebo exit rate.

![Latency deconvolution](figures/latency.png)

*Figure 2. Exits by time after the filing: observed, placebo (no filing), and the signal recovered by deconvolution, with 90% intervals from resampling days. 4,105 in-session events, R = 7.5%, F = 3.8%.*

| where real impact lands | all in-session filings | filed after 10:30 | filed 09:30–10:30 |
|---|---|---|---|
| first counted bar (the first full trading hour after filing) | **55%** [46, 65] | 60% [50, 71] | 39% [22, 57] |
| bars 1–6 (the next six trading hours) | **38%** | 35% | 49% |
| bars 7–13 (the seven after that) | 7% [0, 13] | 5% | 11% |
| bars 14–35 (beyond two sessions of trading) | **0%** [0, 0] | 0% | 0% |

**About half of the impact of an in-session filing is visible by the end of the first full trading hour after it, most of the rest within the next six trading hours, and essentially none after two sessions.** The original Phase 2 estimate on the uncleaned sample was 57% / 35% / 8% / 0%. So cleaning moved the numbers little, and the conclusion not at all.

**A misfit, and why it does not change the conclusion.** The deconvolution returns the probability mass it had to clip, as a check on the mixture model. Here that mass is 0.16, up from 0.02 before the timestamp fix. Real events show *fewer* late exits than the placebo null implies: 0.98% of fully watched events exit in bars 14–35, against 1.50% of placebo windows. Early censoring is not the cause, because the events watched through all 35 bars show the same deficit. The quiet periods after real filings are simply calmer than placebo periods, which makes F an overestimate of real events' noise and p an underestimate. Pinning p instead so that the late bin holds no signal gives p ≈ 0.70, with 50% / 41% / 9% / 0%. That is the same answer. So between a third and a half of detected in-session impacts are noise, and the timing split is robust to which.

### 6.2 Detection: whether a filing moves the price depends mostly on what kind of filing it is

*Detection* asks whether a filing's impact becomes visible within the window at all. Out of sample, over five purged walk-forward folds (2,865 events, 199 with detected impact):

| C-index (Harrell) | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean |
|---|---|---|---|---|---|---|
| item baseline | 0.604 | 0.633 | 0.634 | 0.647 | 0.662 | **0.636** |
| discrete hazard | 0.644 | 0.604 | 0.592 | 0.691 | 0.721 | **0.650** |
| mixture-cure | 0.639 | 0.608 | 0.636 | 0.668 | 0.710 | **0.652** |
| hazard, labels shuffled within weeks | 0.510 | 0.459 | 0.508 | 0.443 | 0.634 | 0.511 |

| fold means | AUC by first bar | AUC by bar 13 (~2 sessions) | AUC by bar 35 | integrated Brier (lower is better) |
|---|---|---|---|---|
| item baseline | 0.630 | 0.652 | 0.636 | 0.0584 |
| discrete hazard | 0.661 | 0.669 | 0.656 | 0.0588 |
| mixture-cure | 0.697 | 0.673 | 0.651 | 0.0587 |

The **item baseline** — a Kaplan–Meier curve per 8-K item, fitted on training folds only — ranks filings at C = 0.64. Earnings filings (Item 2.02) show an impact two to five times as often as the other common items (14.8% against 3–7%). That is unsurprising: earnings announcements are the classic information event (Beaver 1968; Ball & Brown 1968).

The nine features beyond item type add **+0.016** (mixture-cure over the baseline: better in 4 of 5 folds, paired p = 0.29). No time-dependent AUC comparison is significant, and every day-resampled interval includes zero. On the Brier score, which checks the probabilities themselves, both models are slightly *worse* than the baseline. The shuffled-label null collapses to 0.51. Its fold 4 value of 0.63 shows how far a single fold moves by chance with 26–48 resolved events per fold.

![Detection](figures/detection.png)

*Figure 3. Left: time-dependent AUC, mean of five folds — the models sit 0.01–0.03 above the item baseline, within fold-to-fold noise. Right: calibration at the horizon, pooled. All three track the diagonal.*

**It was not always so.** Before the timestamp rules the same models beat the baseline decisively: C +0.036 with p = 0.012, and AUC within two sessions +0.051 with p = 0.001. The second-strongest driver was the hour of day. That edge came from the model learning to recognise stale news. A first-hour filing is often the formal copy of a morning press release, and the price was still digesting the release. With those events gone:
- first-hour filings resolve no more often than midday ones (8.4% vs 8.3%, down from 12.3%);
- hour of day drops out as a driver (+0.030 → +0.003 AUC when shuffled);
- the model's edge goes with it.

**What survives beyond item type** (signs from the hazard model, which converges in every fold):

- **Friday filings are detected less often** — 4.2% vs 8.0%, negative in 5 of 5 folds. DellaVigna & Pollet (2009) found the same direction for Friday earnings announcements, though their result concerns immediate versus delayed response, and this is detection within five sessions.
- **Elevated pre-event volume predicts detection** (positive in 5 of 5). That fits attention — Barber & Odean (2008) use abnormal volume as its proxy — or news already circulating before the filing.
- **Detectability depends on liquidity.** AUC is 0.70–0.72 for liquid, calm stocks and 0.57 for illiquid, volatile ones, even though the latter show impacts most often. Plausibly more of their band crossings are noise.
- **Congestion** (Hirshleifer, Lim & Teoh 2009) could not be tested. The only available proxy, events per day in this sample, is too weak.

### 6.3 Timing: not detectably predictable

*Timing* asks: among filings whose impact does show, can the model predict which show it sooner? The test is the rank correlation between predicted and actual time to impact, ranked within each fold, on the 199 resolved out-of-sample events:

| model | ρ | 95% CI (days resampled) | permutation p |
|---|---|---|---|
| mixture-cure, timing part | +0.154 | [+0.002, +0.291] | 0.034 |
| discrete hazard | +0.035 | [−0.112, +0.174] | 0.64 |

The mixture-cure number looks like a finding, and it is not one:

- **It rests on two unconverged fits.** Per fold it is +0.22, +0.21, −0.08, +0.11 and +0.39, and the two largest come from the two folds where EM had not converged. On the three converged fits alone, ρ = +0.06.
- **It is the fourth look at this quantity**, across four sample definitions: +0.10, +0.13, +0.08, +0.15. Every estimate has been positive and none robust. Four looks at a borderline p-value are not evidence.
- **This sample cannot settle it.** Detecting ρ = 0.15 with 80% power would take about 330 resolved events, against the 199 here.

**The honest statement:** any per-event timing signal in these features is small, and this sample cannot establish it. The latency *distribution* is real and measurable (Section 6.1). What these features cannot do is say *which* filings will be slow.

## 7. What went wrong on the way

The running log ([NOTES.md](NOTES.md)) records every reversal. These are the ones that changed an answer:

| | what I believed | what the data said |
|---|---|---|
| 1 | a band of k = 2 standard deviations is conventional and fine | 17.6% false exits on placebo windows. Calibrated k = 3.34 (daily), 3.49 (hourly). |
| 2 | daily prices can measure latency | 80% of detected impact lands on day 0, and the slow tail is mostly noise: a detection model "wearing a latency costume". Pivoted to hourly data. |
| 3 | items other than earnings land in-session more often, giving a bigger sample | every item sits at 7–8% in-session, earnings at 5.7%. Using all material items was still right, for sample size. |
| 4 | no item beats earnings for impact (n = 87) | at n = 3,396, earnings resolve 2–3× as often as any other item |
| 5 | the mixture-cure model is not identified on this data | it is (a 9-unit likelihood spread across starts). My multi-start code had compared runs that had not converged. |
| 6 | timing is weakly predictable (ρ = +0.128, p = 0.011) | after cleaning, +0.08 with a confidence interval including zero. About a third of the original was contamination. |
| 7 | the features predict detection beyond filing type (C-index p = 0.012), and hour of day is the second-strongest driver | both were stale news. With the clock fixed, the gain is +0.016 (p = 0.29) and hour of day drops out. |
| 8 | my censoring-weighted Brier estimator was correct | its tie rule biased every score low by up to 0.002. Found by testing against simulation. |

Most code-level bugs were silent rather than loud. Each was caught by a test written to fail if the bug existed:

- SEC error pages cached as data;
- UTC timestamps read as New York time;
- pandas returning a zero-column frame from an empty `.apply`;
- a baseline fitted on train and test concatenated;
- a mixture-cure likelihood scoring early-censored events as if watched to the horizon (fitted π = 0.308 against a true 0.5).

## 8. Limitations, and what would make this wrong

- **Survivors only.** Delisted companies cannot be priced on free data. The firms that vanish are the slow-diffusing ones, so the latency reported here is biased toward fast.
- **Hourly resolution.** The first counted bar starts up to an hour after `t0`, and any reaction inside that first hour is discarded. For a first-hour filing the opening bar cannot be checked for earlier movement, only the overnight gap before it. Latency finer than an hour is invisible.
- **The clock.** Two rules close the earlier-day and the pre-market gaps between news and filing. Four smaller gaps stay open:
  - a same-day pre-market release with a quiet open looks like fresh news, and so does a release in the hour before the filing;
  - stale news the filing does not date — an offering agreed days earlier and furnished without a release date — is kept;
  - a *later* filing's press release can reach the market before its own 8-K, and its move is then credited to the earlier event (about 2% of impacts);
  - a filing accepted after 15:30 shares its first counted bar with the next morning's pre-market filings.

  The ten most confident false alarms of the final model are these cases and volatile microcaps.
- **Individual labels are noisy.** The band admits 5% false exits by construction, and between a third and a half of detected in-session impacts are noise. The deconvolution corrects the *distribution*; it cannot say which individual event is which.
- **The mixture-cure model is weakly identified.** Its EM did not converge in two of five folds (three before the timestamp fix). Its predicted curves are sound — the data pin S(t) — but its split into "whether" and "when" is not.
- **Censoring weights assume** that, within an item type, being cut off by a later filing is unrelated to the outcome. A company that files *because* its price moved breaks that assumption, in an unknown direction.
- **Data defects found and left in**:
  - one reverse split Yahoo never adjusted for;
  - 11.7% of label windows stretched by hours with no trades, where "bar n" is later than n trading hours.

**What would change the conclusions.**

- An intraday source with delisted history (CRSP, TAQ) would fix survivorship and resolution at once.
- Newswire timestamps would give the true information-arrival time.
- About three times as many resolved events would make the timing question decidable either way.

## 9. Reproducing

```bash
uv sync
uv run pytest                                      # 220 tests, about a minute single-threaded
uv run python -m event_latency.prices.cache_hourly # the hourly archive (see caveat)
uv run python -m event_latency.dataset             # labelled in-session events
uv run python -m event_latency.eval.walkforward    # purged walk-forward fits, saved as Parquet
uv run python scripts/final_results.py             # C-index table, null test, timing (Section 6.3)
uv run python scripts/detection_eval.py            # AUC(t), Brier, calibration, slices, drivers
uv run python scripts/deconvolution.py             # the latency distribution (Section 6.1)
uv run python scripts/figure_latency.py            # Figure 2
```

`config/config.yaml` holds every setting but one. The SEC requires a real contact email in its User-Agent, so set the environment variable `SEC_USER_AGENT` first, e.g. to `Jane Doe jane@example.com`. `scripts/gap_calibration.py` and `scripts/release_validation.py` validate the two timestamp rules of Section 4.

**Caveat: the price archive cannot be fully re-fetched.** Yahoo serves only the last 730 days of hourly bars, and this project accumulated its archive from October 2023. A fresh clone rebuilds only the most recent two years. Numbers quoted from earlier phases (the daily-data study, the first calibrations) come from the running log, not from these scripts.

## References

- Ball, R. & Brown, P. (1968). An empirical evaluation of accounting income numbers. *Journal of Accounting Research* 6(2).
- Barber, B. M. & Odean, T. (2008). All that glitters: The effect of attention and news on the buying behavior of individual and institutional investors. *Review of Financial Studies* 21(2).
- Beaver, W. H. (1968). The information content of annual earnings announcements. *Journal of Accounting Research* 6 (Supplement).
- DellaVigna, S. & Pollet, J. M. (2009). Investor inattention and Friday earnings announcements. *Journal of Finance* 64(2).
- Gerds, T. A. & Schumacher, M. (2006). Consistent estimation of the expected Brier score in general survival models with right-censored event times. *Biometrical Journal* 48(6).
- Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine* 18.
- Hirshleifer, D., Lim, S. S. & Teoh, S. H. (2009). Driven to distraction: Extraneous events and underreaction to earnings news. *Journal of Finance* 64(5).
- Hong, H., Lim, T. & Stein, J. C. (2000). Bad news travels slowly: Size, analyst coverage, and the profitability of momentum strategies. *Journal of Finance* 55(1).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7. Wiley.
- Uno, H., Cai, T., Tian, L. & Wei, L. J. (2007). Evaluating prediction rules for t-year survivors with censored regression models. *Journal of the American Statistical Association* 102.
