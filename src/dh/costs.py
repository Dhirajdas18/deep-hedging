"""Indian trading costs and the delta-band hedge the learned hedge competes with (copied from
delta-hedging-simulator: dhs/rebalance.py trade_cost and the band rule of hedge_rule,
dhs/gamma.py option_cost, dhs/verdict.py BANDS).

Rates from 1 Apr 2026 (zerodha.com/charges, checked 2026-11-23), applied to every year ("what it
would cost now"). Futures: STT 0.05% of sale value; NSE 0.00183% and SEBI 0.0001% of traded value;
stamp 0.002% of buy value; Rs 20 an order; GST 18% on brokerage + NSE + SEBI. Options: STT 0.15% of
premium on sales, NSE 0.03553%, SEBI 0.0001%, stamp 0.003% on purchases, Rs 20 an order, plus half
of an assumed 1-point spread. The book is 10 lots of 65 (650 units), futures treated as divisible.
"""

import math

import numpy as np

from dh import bs

UNITS = 650  # 10 lots of 65
NSE, SEBI, STAMP, STT, BROKER, GST = 0.0000183, 0.000001, 0.00002, 0.0005, 20.0, 0.18
RATE_BUY = NSE * (1 + GST) + SEBI * (1 + GST) + STAMP
RATE_SELL = NSE * (1 + GST) + SEBI * (1 + GST) + STT
ORDER = BROKER * (1 + GST) / UNITS  # Rs per unit of NIFTY per order
OPT_NSE, OPT_SEBI, OPT_STAMP, OPT_STT, HALF_SPREAD = 0.0003553, 0.000001, 0.00003, 0.0015, 0.5
BANDS = {"call": 0.03, "put": 0.01}  # chosen on 2015-2020 in delta-hedging-simulator's finding 3
# STT on sales by date, for the dated-rate figures beside the check (before each date: that rate;
# from 2026-04-01: STT and OPT_STT). Finance Act 2023 (Apr 2023), Budget 2024 (1 Oct 2024).
FUT_STT_DATES = (("2023-04-01", 0.0001), ("2024-10-01", 0.000125), ("2026-04-01", 0.0002))
OPT_STT_DATES = (("2023-04-01", 0.0005), ("2024-10-01", 0.000625), ("2026-04-01", 0.001))


def _dated(d, schedule, now: float) -> float:
    for until, rate in schedule:
        if d < np.datetime64(until):
            return rate
    return now


def fut_stt(d) -> float:
    """Futures STT on sales in force on day d."""
    return _dated(np.datetime64(d), FUT_STT_DATES, STT)


def opt_stt(d) -> float:
    """Options STT on the premium of sales in force on day d."""
    return _dated(np.datetime64(d), OPT_STT_DATES, OPT_STT)


def trade_cost(units, F):
    """Cost (Rs per unit of NIFTY hedged) of buying (units > 0) or selling futures at F."""
    if units == 0:
        return 0.0
    rate = RATE_BUY if units > 0 else RATE_SELL
    return abs(units) * F * rate + ORDER


def option_cost(units, premium, stt: float = OPT_STT):
    """Cost (Rs per unit of NIFTY in the book) of buying (units > 0) or selling options."""
    if units == 0:
        return 0.0
    v = abs(units) * premium
    side = OPT_STAMP if units > 0 else stt
    return (v * (side + (OPT_NSE + OPT_SEBI) * (1 + GST)) + BROKER * (1 + GST) / UNITS
            + abs(units) * HALF_SPREAD)


def band_hedge(F, t, K, T, r, sigma, kind, settle, band):
    """Hedged P&L after futures costs of a short option sold at `sigma` on one path, rebalanced to
    the Black-76 delta whenever it has moved more than `band` from the held amount (the first day
    always trades). Returns (pnl, futures cost, trades), cash moved to expiry at r."""
    F, t = np.asarray(F, float), np.asarray(t, float)
    prem = float(bs.black76(F[0], K, T, r, sigma, kind))
    held, hedge, cost, trades = 0.0, 0.0, 0.0, 0
    for i in range(len(F) - 1):
        target = float(bs.delta(F[i], K, T - t[i], r, sigma, kind))
        new = target if (i == 0 or abs(target - held) > band) else held
        if new != held:
            cost += trade_cost(new - held, F[i]) * math.exp(r * (T - t[i]))
            trades += 1
            held = new
        hedge += held * (F[i + 1] - F[i]) * math.exp(r * (T - t[i + 1]))
    pay = max(settle - K, 0.0) if kind == "call" else max(K - settle, 0.0)
    return prem * math.exp(r * T) - pay + hedge - cost, cost, trades
