# Deep Hedging

[![CI](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/ci.yml)
[![Deep hedging lab](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/deep-hedging/)

A neural network that learns how many NIFTY futures to hold against a sold option each day, after
Indian trading costs, instead of the Black–Scholes delta. Trained on simulated and resampled NIFTY months,
chosen on real 2015–2020 months and tested once on real 2021–2026 months against a delta band (NSE's daily
F&O bhavcopy and the NSE bhavcopy archive, with Yahoo Finance for NIFTY before 2013). Only derived results
are committed; the raw NSE data stays local.

**Live deep hedging lab: [dhirajdas18.github.io/deep-hedging](https://dhirajdas18.github.io/deep-hedging/)**,
see the training months beside real ones and, as each part ships, how the learned hedge differs from
the textbook one.

## Features

- [x] The training months: a fitted GARCH simulator and resampled history, checked against real months
- [ ] Deep hedging without costs: the network recovers the Black–Scholes delta
- [ ] With Indian costs: the network learns when not to trade
- [ ] Which risk the hedge fights: variance, expected shortfall or entropic risk
- [ ] Choosing the training source and risk setting on 2015–2020
- [ ] Once-only check on 2021–2026 against the delta band
- [ ] Does a learned hedge make selling and hedging NIFTY options worth it

## Findings

### 1. A fitted GARCH model reproduces real 2015–2020 months; resampled 2007–2014 history is far too wild

<a href="docs/img/months.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/months.png"><img src="docs/img/months.gif" alt="NIFTY futures moves after each sale: 71 real months 2015-2020 in grey against the 5%, median and 95% lines of months simulated by the fitted GARCH model and by resampled 2007-2014 history" width="720"></picture></a>

<a href="docs/img/month_stats.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/month_stats.png"><img src="docs/img/month_stats.gif" alt="For five statistics, the real 2015-2020 value against the range each training source produces: the GARCH source covers all five, the resampled source misses all five" width="720"></picture></a>

A network can't learn to hedge from 71 real months, so it trains on made-up ones. Both sources are
fitted only on NIFTY's daily close from September 2007 to December 2014 (Yahoo Finance before the NSE
archive starts in February 2013; the two agree to 0.000005% on the 457 days they share), so the
2015–2020 months used to choose the hedge and the 2021–2026 months used to test it stay unseen. Source
A is a GJR-GARCH model (volatility that clusters and rises more after falls than after rises) with
skewed fat-tailed daily shocks; each month starts at the volatility of NIFTY's last 20 days before the
sale. Source B joins random 5-day runs of real 2007–2014 returns. Both copy each real month's terms
(strike, days to expiry, the volatility the option was sold at) and have no drift. For each statistic,
the real months' median is compared with the 5–95% range of that median over 200 groups of 142
simulated option months.

- **Source A matched all five statistics.** Median realised volatility: real 12.7%, A's range 12.5–14.4%.
  Median worst day: real −1.52%, A −1.67 to −1.43%. Days moving more than 3%: real 2.0%, A 1.4–3.5%.
- **Source B missed all five.** Its months move at 20.9–23.3% a year against the real 12.7%, and 5.8–7.7%
  of its days move more than 3% against 2.0%. The 2007–2014 returns it resamples moved at 26.0% a year
  and include 2008.
- **The delta-band book makes money in A's months and loses in B's.** Median sold option after costs:
  real +0.11% of NIFTY, A +0.05 to +0.12%, B −0.51 to −0.25%. A network trained on B learns in a world
  where selling options loses.
- **The fitted model has volatility that lasts and reacts to falls.** Falls add 0.141 to the next day's
  variance weight against 0.011 for rises; persistence 0.993; long-run volatility 29.7% a year (the
  2007–2014 average, pulled up by 2008).
- **Real tails sit inside A's wide range.** Excess kurtosis of all real days is 25.1 (March 2020); A's
  groups range from 3.8 to 48.9, B's from 4.4 to 16.0.

## Quick start

```bash
uv sync
DH_LAKE_DIR=/path/to/lake uv run dh report months   # topics: months
uv run python scripts/build_site.py                  # the lab page -> site/index.html
uv run pytest -q
```

Data: `DH_IV_DIR` points to implied-vol-surface (its SVI table of NIFTY options) and `DH_LAKE_DIR` to a
folder holding `market.parquet` with NIFTY's daily close. Neither is committed.

## Design

- `src/dh/data.py`: real NIFTY option months (sold call and put, forward path to expiry); refuses the
  2021+ test months outside the once-only check.
- `src/dh/bs.py`: Black-76 price and delta.
- `src/dh/costs.py`: Indian futures and option costs at 2026 rates, and the delta-band hedge to beat.
- `src/dh/sources.py`: NIFTY 2007–2014 (lake + Yahoo Finance), the GJR-GARCH fit and simulator (A) and
  the 5-day block bootstrap (B).
- `src/dh/months.py`: real vs simulated month statistics; `src/dh/reports.py`: `dh report <topic>`.
- `src/dh/site.py`, `src/dh/page.html`: the lab page.
- Conventions: money in rupees per unit of NIFTY, results in % of NIFTY's value; one hedge decision per
  trading day at the close; rate 6.5% a year.
- Data: NSE F&O bhavcopy via implied-vol-surface, NSE bhavcopy archive, Yahoo Finance (NIFTY 2007–2012).
- Charts: one per finding, a GIF that grows and a large PNG, in `docs/img`.

Research only, not investment advice. MIT licence.
