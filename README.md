# Deep Hedging

[![CI](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/ci.yml)
[![Deep hedging lab](https://github.com/Dhirajdas18/deep-hedging/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/deep-hedging/)

A neural network that learns how many NIFTY futures to hold against a sold option each day, after
Indian trading costs, instead of the Black–Scholes delta. Trained on simulated and resampled NIFTY months,
chosen on real 2015–2020 months and tested once on real 2021–2026 months against a delta band (NSE's daily
F&O bhavcopy and the NSE bhavcopy archive, with Yahoo Finance for NIFTY before 2013). Only derived results
are committed; the raw NSE data stays local.

**Live deep hedging lab: [dhirajdas18.github.io/deep-hedging](https://dhirajdas18.github.io/deep-hedging/)**,
see the training months beside real ones, how the learned hedge differs from the textbook one, and how it
did against a delta band on months it never saw.

## Features

- [x] The training months: a fitted GARCH simulator and resampled history, checked against real months
- [x] Deep hedging without costs: the network recovers the Black–Scholes delta
- [x] With Indian costs: the network weighs trading cost against risk
- [x] Which risk the hedge fights: variance, expected shortfall or entropic risk
- [x] Choosing the training source and risk setting on 2015–2020
- [x] Once-only check on 2021–2026 against the delta band
- [x] Does a learned hedge make selling and hedging NIFTY options worth it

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
the real months' median is compared with the 5–95% range of that median over 200 groups of 71
simulated months (a month's call and put share one path, in the real data and in the simulations).

- **Source A matched all five statistics.** Median realised volatility: real 12.7%, A's range 12.1–14.5%.
  Median worst day: real −1.52%, A −1.69 to −1.36%. Days moving more than 3%: real 2.0%, A 1.1–4.2%.
- **Source B missed all five.** Its months move at 20.6–23.9% a year against the real 12.7%, and 5.3–8.2%
  of its days move more than 3% against 2.0%. The 2007–2014 returns it resamples moved at 26.0% a year
  and include 2008.
- **The delta-band book makes money in A's months and loses in B's.** Median month (call plus
  put) after costs: real +0.26% of NIFTY, A +0.05 to +0.32%, B −1.35 to −0.68%. A network trained on B learns in a world
  where selling options loses.
- **The fitted model has volatility that lasts and reacts to falls.** Falls add 0.141 more to the next day's
  variance weight against 0.011 for rises; persistence 0.992 (shocks are falls on 49.3% of days); long-run volatility 28.0% a year (the
  2007–2014 average, pulled up by 2008).
- **Real tails sit inside A's wide range.** Excess kurtosis of all real days is 25.1 (March 2020); A's
  groups range from 2.4 to 35.9, B's from 2.5 to 17.4.

### 2. Without costs, the network learns the Black–Scholes delta; trained on source A it hedges A's months better but not real ones

<a href="docs/img/nocost.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/nocost.png"><img src="docs/img/nocost.gif" alt="Futures held per option across NIFTY's distance from the strike, at 20 and 5 days left: the Black-76 delta, the network trained on Black-Scholes months and the network trained on source A" width="720"></picture></a>

Deep hedging (Buehler, Gonon, Teichmann and Wood, 2019) replaces the hedging formula with a small
network: at each close it sees the time left, how far NIFTY's futures are from the strike, the
volatility the option was sold at, NIFTY's trailing 20-day volatility and the hedge already held, and
answers with the number of futures to hold (0 to 1 for the call, −1 to 0 for the put). Without costs
the hedge already held tells it nothing, so that input is switched off here. It is trained by
making the hedged result of 50,000 months as steady as possible (smallest variance), here with no
trading costs, and scored on 10,000 months it never saw. One network per option: 5 inputs, two layers
of 32 (SiLU), trained with Adam, step size 3e−3 decaying on a cosine, 100 passes in batches of 1,024.
These settings replaced a first run (step 1e−3, batch 4,096, 60 passes) that failed the sanity check
below; that run had also printed its real 2015–2020 results, and the change was tuned on Black–Scholes
calls only. First the sanity
check: on Black–Scholes months (each option's futures moving at the constant volatility it was sold
at) the best answer is the Black–76 delta. Then source A's months, and the 71 real 2015–2020 months, where the 90% range comes
from resampling the months (both hedges on the same months).

- **On Black–Scholes months it finds the delta.** Call: 0.008 futures from the delta on average, spread of
  the hedged result 0.428% of NIFTY against the delta's 0.425%. Put: 0.006 away, 0.379% against 0.374%.
- **On source A's months it beats the delta.** Spread 0.850% against 0.887% for the call and 0.689%
  against 0.743% for the put, on held-out months.
- **On the real months it is no better.** Trained on A: spread 0.570% against the delta's 0.516% for the
  call (ratio 1.10, 90% range 0.98 to 1.30) and 0.647% against 0.561% for the put (1.15, 0.88 to 1.41).
  Trained on Black–Scholes months: ratios 0.99 (0.97 to 1.02) and 1.01 (0.98 to 1.03). Every range
  includes 1: 71 months can't tell these hedges apart.
- **Trained on A, the put holds fewer futures deep below the strike.** The put trained on A holds −0.75 futures when NIFTY
  is 8% below the strike with 20 days left (volatility 13%), where the delta and the Black–Scholes-trained
  network hold −0.99 and −0.98.

### 3. With Indian costs the network has a steadier result than any delta band on simulated months, but not on real ones

<a href="docs/img/costs.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/costs.png"><img src="docs/img/costs.gif" alt="Average result after costs against its spread on held-out simulated months: networks trained with five risk settings have smaller spreads than delta bands from daily hedging to a 0.1 band; for the put the wider bands have higher averages" width="720"></picture></a>

Now every futures trade pays India's 2026 charges (STT 0.05% on sales, stamp duty on buys, exchange and
SEBI fees, GST and ₹20 an order on a 10-lot book). With costs, the network must weigh saving money
against risk, so it is trained to maximise the average result minus λ/2 times its variance (λ from 0.5,
mostly cost-saving, to 8, mostly risk-cutting), with the hedge it already holds as an input. Its rivals:
hedging to the Black–76 delta every day, or only when the delta has moved more than a band (0.01 to 0.1
futures; the book of [delta-hedging-simulator](https://github.com/Dhirajdas18/delta-hedging-simulator)'s finding 7 uses 0.03 for the call and 0.01 for the put). Everything is scored on 10,000
held-out source-A months, then on the 71 real 2015–2020 months. Nothing here is chosen on the real
months, but those band widths were chosen on these same months (delta-hedging-simulator's finding 3), which favours the bands.

- **On simulated months the networks are steadier than every band.** Call spreads 0.852–0.870% of NIFTY
  against 0.894–0.904% for the bands; put 0.697–0.699% against 0.751–0.774%. The worst 5% of call months
  average −2.51% against −2.68 to −2.70%.
- **The averages don't always beat the bands.** Call: networks −0.060 to −0.051% against −0.070 to −0.056%
  for the bands (band 0.1 beats λ 2, 4 and 8). Put: networks +0.001 to +0.006% against +0.001 to +0.015%;
  bands of 0.03 and wider all average more than every network.
- **A network trained without costs is nearly as steady.** Trained only to cut variance and then charged
  the same costs, it has a spread of 0.853% (call) and 0.695% (put) on the same held-out months. Training
  with costs mostly buys a little average: call −0.051% at λ 0.5 against −0.062% without. The network
  still trades every day (18.9 times a month), in smaller steps.
- **On the real months the networks are worse.** Call spreads 0.578–0.617% against 0.516–0.537% for the
  bands; put 0.637–0.681% against 0.565–0.601%. Call plus put, after futures and option costs, the
  band book makes +0.113% of NIFTY a month and the λ-1 network book +0.054%; the difference, −0.060%,
  has a 90% range of −0.144% to +0.016% over resampled months.
- **Futures costs are small.** The band book pays 0.039% (call) plus 0.027% (put) = 0.066% of NIFTY a
  month in futures costs on the real months, the most any hedge could save on them.

### 4. The risk the network is trained on moves the hedge and the tail; under every risk tried, the premium received is too small

<a href="docs/img/risk.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/risk.png"><img src="docs/img/risk.gif" alt="The worst 10% of held-out simulated months for networks trained on five risk measures: the mean–variance and expected-shortfall networks sit close together near the top, and the entropic networks are mostly the lowest" width="720"></picture></a>

Same months, costs and training as finding 3, but the network is trained against five measures of risk of
the monthly result x (% of NIFTY, after futures costs): mean–variance (−mean + λ/2·variance, λ 1 and 4);
expected shortfall 95% (the average loss in the worst 5% of months); and entropic risk
((1/γ)·log of the average of e^(−γx), γ 1 and 4), which punishes the worst months hardest. Scored on the
same 10,000 held-out source-A months, then, reported only, on the 71 real 2015–2020 months. All three
measures shift by exactly c when c is added to every month, so the extra premium at which selling and
hedging is just worth it equals the risk itself.

- **Each network does best, or nearly, on its own measure.** The shortfall network has the lowest
  worst-5% average: 2.36% of NIFTY for the call against 2.50–3.07% for the others, 1.88% for the put
  against 2.12–2.75%. Each mean–variance network is a near-tie with the other λ on its own measure (call λ 1 scores 0.4245
  against 0.4234 for λ 4; put λ 4 scores 0.9707 against 0.9669 for λ 1). So two of the four misses are
  these near-ties. The other two are entropic: on the call, the γ-4 measure scores the γ-1 network 11.58
  and the γ-4 network 12.08; on the put, the γ-1 measure scores the γ-4 network 3.40 and the γ-1 network
  3.79 (not investigated).
- **The risk chosen moves the hedge away from the delta.** The average distance from the Black–76 delta
  is 0.03–0.05 futures for mean–variance, 0.10–0.15 for shortfall and 0.12–0.28 for entropic.
- **Each buys a different tail.** Shortfall cuts the worst-5% average but not the single worst month (put
  −19.6% against −14.4% for mean–variance λ 1). Entropic cuts only the single worst month (call −13.9%
  against −16.9%; put −11.9% against −14.4%). Over the rest of the worst 10% of months its results are
  mostly the lowest (chart), its worst-1% average is about the same (call 4.57–4.78% against 4.58–4.70%; put
  4.13–4.20% against 4.12–4.20%) and its spread is wider (up to 1.16% call and 1.27% put, against 0.85% and
  0.70%).
- **The premium received is too small under every risk.** The average result is close to zero (−0.059%
  to +0.020%), so the premium only pays for the payoff and the costs. Any of these risks asks for more:
  from 1.24× the premium (call, mean–variance λ 1: +0.425% of NIFTY on 1.736% received) to 20.97× (put,
  entropic γ 4: +9.676% on 0.485%). These figures rest on source A's tails (the networks' worst held-out
  months are −11.9% to −19.6%) and on one training run per measure.
- **On the real months, reported only, the shortfall network has the mildest put tail.** Put: worst month
  −2.37% against −3.82% to −4.37%, worst-4-month average 1.39% against 1.94–2.91%. Call: its worst month is the
  mildest, −1.90% against −2.23% to −4.65%, but not its worst-4-month average (1.503% against 1.495% for
  mean–variance λ 4). The entropic networks spread widest there (0.87–1.34%). Averages: call from
  −0.132% (entropic γ 4) to +0.054% (mean–variance λ 4); put from −0.033% to +0.047%. Topic 5 chooses by
  the rule fixed in advance.

### 5. No learned hedge passes the rule on 2015–2020; the fallback picks source A with mean–variance λ 1, which trails the delta band on average

<a href="docs/img/choose.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/choose.png"><img src="docs/img/choose.gif" alt="Running total of the call plus put book over the 71 real 2015 to 2020 months: the delta band ends highest, the chosen network and the other nine candidates below it, several ending under zero" width="720"></picture></a>

Ten candidates: two training sources (A, the fitted GARCH; B, 5-day blocks of 2007–2014 returns) times
the five risks of finding 4. Each is scored only on the 71 real 2015–2020 months, as the call-plus-put
book after futures and option costs. The rule was pushed before the run ([runs/choice-rule.md](runs/choice-rule.md)):
keep candidates whose average month is above zero and whose worst fall (largest drop of the running
total) is at most 2 years of their own average profit, take the highest average; if none qualify, take
the smallest worst fall.

- **No candidate qualifies.** The best averages are +0.072% (A, mean–variance λ 4) and +0.054% of NIFTY a
  month (A, mean–variance λ 1). Their worst falls, 8.53% for both, are far above their limits of 1.72%
  and 1.28%. Five candidates lose money on average.
- **So the rule takes the smallest worst fall: A, mean–variance λ 1** (8.525% against 8.532% for λ 4, a
  near-tie). Its average is +0.054% a month with t 0.40, and its worst month is −6.50%.
- **Source A beats source B on mean–variance and expected shortfall; B is ahead on both entropic
  settings.** Mean–variance and shortfall: A +0.022% to +0.072% with falls of 8.5–9.6%, B −0.007% to
  +0.011% with falls of 10.5–13.0%. Entropic: B −0.067% and −0.174% (falls 13.5% and 18.6%), A −0.119% and
  −0.180% (17.0% and 26.5%).
- **The delta band is better, reported beside.** +0.113% a month (t 0.99), worst month −4.10%, worst fall
  6.53%. It would not pass the rule either (limit 2.71%). The chosen hedge minus the band is −0.060% a
  month, with a 90% range of −0.144% to +0.017% over resampled months (finding 3's resample of the same
  months gives +0.016%), so the gap could be zero. The band widths were chosen on
  these same months (delta-hedging-simulator's finding 3), which favours the band.
- **The chosen networks' weights** are saved in `docs/data/choose.json`; topic 6 tests exactly these, once,
  on 2021–2026.

### 6. Once-only check on 2021–2026: the learned hedge fails all three conditions and trails the delta band

<a href="docs/img/check.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/check.png"><img src="docs/img/check.gif" alt="Running total of the call plus put book over the real 2021 to 2026 months: the delta band ends above the network" width="720"></picture></a>

The networks chosen in finding 5 (source A, mean–variance λ 1) against the delta band (0.03 call, 0.01
put), on the 70 real months from 2021-01 to 2026-10. Nothing was trained or chosen on these months. The
rule was pushed before the run ([runs/check.json](runs/check.json)). It pins the networks by a hash, and
the run marks the file so it can't run again. The learned hedge passes only if all three hold, with 2026
rates: (1) it beats the band per month on average with a one-sided block-bootstrap p below 0.05; (2) its
own book has t ≥ 2; (3) its worst fall is at most 2 years of its average profit.

- **It fails all three.** The network book makes +0.118% of NIFTY a month against +0.163% for the band:
  network minus band −0.045%, p 0.963 (1: no). Its t is 1.29 (2: no). Its worst fall is 2.957% against a
  limit of 2.833% (3: no).
- **With each trade's own date's tax** (lower before the 2023, 2024 and 2026 rises; reported beside, not part of
  the check): network +0.144%, band +0.193%, difference −0.049%, p 0.972. t is 1.57, and the worst fall
  of 2.857% is within its limit of 3.451%. It still fails conditions 1 and 2.
- **The band's own worst fall is smaller:** 2.466% against 2.957% at 2026 rates.

### 7. A learned hedge does not make selling and hedging NIFTY options worth more than a delta band

<a href="docs/img/verdict.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/verdict.png"><img src="docs/img/verdict.gif" alt="Running total of the network book minus the delta-band book from 2015 to 2026: it rises through 2015, falls below zero, drops sharply in February 2020 and keeps drifting down through the 2021 to 2026 check" width="720"></picture></a>

The question this repo set out to answer: with India's costs, does a hedge learned by a network make the
monthly NIFTY option sale (at-the-money call plus 95% put, each hedged with futures) pay better than the
simple delta band? Read from the committed results of findings 5 and 6, both at 2026 rates.

- **No.** The chosen network's book trails the band's by 0.060% of NIFTY a month on 2015–2020, where it
  was chosen, and by 0.045% on 2021–2026, where it was tested once. Over all 141 months that is −0.052% a
  month, a running total of −7.38% of NIFTY.
- **Where it lost.** On 2015-01 to 2020-01 the gap is small: −0.46% of NIFTY in all (−0.008% a month).
  February to November 2020 cost −3.77%, February alone −2.401%. On 2021–2026 it drifted down steadily:
  −3.15% (−0.045% a month), with the network ahead in 51% of months.
- **The sale itself.** With the band, the book makes +0.113% of NIFTY a month on 2015–2020 and +0.163% on
  2021–2026. With the network it makes +0.054% and +0.118% (t 1.29 on the check), below the check's
  t ≥ 2.
- **On simulated months the network did look better** (findings 2 and 3: steadier than the daily delta
  and every band).
  That advantage did not show on real months, so a simulated win is not enough to change how options are
  hedged here.

## Quick start

```bash
uv sync
DH_LAKE_DIR=/path/to/lake uv run dh report months   # topics: months, nocost, costs, risk, choose
uv run dh report verdict                             # reads committed results; check ran once (runs/check.json)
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
- `src/dh/net.py`: the hedging network (inputs, P&L, training); `src/dh/hedger.js`: the same network
  and the Black–76 delta in the browser.
- `src/dh/months.py`: real vs simulated month statistics, the worst fall and the choice rule;
  `src/dh/reports.py`: `dh report <topic>`.
- `src/dh/check.py`: the once-only check's guard (pinned networks, runs once) and block-bootstrap p.
- `runs/choice-rule.md`, `runs/check.json`: the rules, pushed before their runs.
- `src/dh/site.py`, `src/dh/page.html` and one `.html` + `.js` pair per section: the lab page, built by
  `scripts/build_site.py`; `src/dh/plots.py`: chart style and the growing GIFs; `src/dh/cli.py`: `dh`.
- Conventions: costs at 2026 rates (each trade's own date's tax shown beside in the check); money in rupees per unit of NIFTY, results in % of NIFTY's value; one hedge decision per
  trading day at the close; rate 6.5% a year.
- Data: NSE F&O bhavcopy via implied-vol-surface, NSE bhavcopy archive, Yahoo Finance (NIFTY 2007-09 to 2013-02).
- Charts: at least one per finding (two for finding 1), a GIF that grows and a large PNG, in `docs/img`;
  `dh report charts` redraws the choice and check charts from the committed results.

Research only, not investment advice. MIT licence.
