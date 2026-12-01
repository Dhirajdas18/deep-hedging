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

- [ ] The training months: a fitted GARCH simulator and resampled history, checked against real months
- [ ] Deep hedging without costs: the network recovers the Black–Scholes delta
- [ ] With Indian costs: the network learns when not to trade
- [ ] Which risk the hedge fights: variance, expected shortfall or entropic risk
- [ ] Choosing the training source and risk setting on 2015–2020
- [ ] Once-only check on 2021–2026 against the delta band
- [ ] Does a learned hedge make selling and hedging NIFTY options worth it

## Findings

The first results are being built.

## Quick start

```bash
uv sync
DH_LAKE_DIR=/path/to/lake uv run dh report <topic>   # topics appear as each part ships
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
- `src/dh/site.py`, `src/dh/page.html`: the lab page.
- Conventions: money in rupees per unit of NIFTY, results in % of NIFTY's value; one hedge decision per
  trading day at the close; rate 6.5% a year.
- Data: NSE F&O bhavcopy via implied-vol-surface, NSE bhavcopy archive, Yahoo Finance (NIFTY 2007–2012).
- Charts: one per finding, a GIF that grows and a large PNG, in `docs/img`.

Research only, not investment advice. MIT licence.
