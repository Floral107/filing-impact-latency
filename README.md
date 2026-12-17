# Filing impact latency

**When a US-listed company files an 8-K, how long does its stock price take to react?**

An 8-K is the form companies use to report major news to the SEC, such as earnings or a merger. This project estimates the delay between the filing and the price reaction, as a distribution over time. It does not predict the direction or the size of the move.

The data runs from October 2023 to September 2026: SEC filing timestamps and hourly prices, which leave 4,105 filings from 1,274 companies after cleaning. The models are survival models (Kaplan–Meier, discrete-time hazard, mixture cure), always tested on filings later than the ones they were trained on.

![Share of price reactions by time after the filing](figures/latency.png)

*When the price reacts, in hourly bars after the filing (seven per trading day). Dark grey: detected price moves, called "exits" in the figure. Light grey: false detections in windows with no filing. Blue: the real reaction left after removing those, with 90% intervals.*

## What it found

- **Speed.** Of the filings that move the price, about 55% show it by the end of the first full trading hour (90% interval 46–65%), most of the rest within the next six trading hours, and essentially none after two trading days.
- **Whether a filing moves the price** depends mostly on its type, with earnings first (C-index 0.64, where 0.5 is chance). Nine further features, such as trading volume and time of day, add nothing significant.
- **Which filings will be slow** could not be predicted. The sample is too small to rule out a weak signal.
- **The clock was the hardest part.** Half of the reactions in the raw data belonged to something else: another filing, news that was out before the filing, or a commodity price.

## What would make this wrong

- Only companies still listed today are included. The missing ones probably react more slowly, so the true delay is likely longer.
- Prices are hourly, so anything faster than an hour is invisible.
- Some news is out shortly before the filing, and SEC timestamps do not show it.

[Section 8 of the report](REPORT.md#8-limitations-and-what-would-make-this-wrong) has the full list.

## Where to read more

- [REPORT.md](REPORT.md): the full write-up, with methods, results and references
- [NOTES.md](NOTES.md): the decision log, including what failed
- [SPEC.md](SPEC.md): the design decisions
- [ELMELET.md](ELMELET.md): the theory, in Hungarian

## Running it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Before downloading anything, set the environment variable `SEC_USER_AGENT` to a name and a real email address, e.g. `Jane Doe jane@example.com`. The SEC requires it. [Section 9 of the report](REPORT.md#9-reproducing) lists the commands for the whole pipeline.

The price data is not in the repository. Yahoo serves only the last 730 days of hourly prices, so a fresh clone cannot rebuild the full sample.

This is a learning project, not investment advice.
