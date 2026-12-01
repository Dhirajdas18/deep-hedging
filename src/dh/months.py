"""Do the training months look like the real ones? Each source makes simulated months that copy
the 2015-2020 validation months' terms; for each statistic, the real months' median is compared
with the spread of that median over many groups of as many simulated months. A source "matches" a
statistic when the real median lies inside the groups' 5th-95th percentile band.

Units are months (71 real): a month's call and put share one path, so path statistics count each
path once and the book adds the call and the put, as delta-hedging-simulator's finding 7 does.
Per month (daily log returns of the forward, sale to settlement): realised volatility (a year, 252
days), worst day, and that book with the delta band, call plus put, after futures and option
costs (% of the forward). Per group, pooling all its daily returns: the share of days moving more
than 3% and the excess kurtosis.
"""

import math

import numpy as np
from scipy.stats import kurtosis

from dh import bs, costs, data

STATS = ("realised vol %", "worst day %", "band book % of F", "days over 3% (pooled share %)",
         "excess kurtosis (pooled)")
POOLED = {"days over 3% (pooled share %)": lambda x: 100 * float((np.abs(x) > 0.03).mean()),
          "excess kurtosis (pooled)": lambda x: float(kurtosis(x))}


def option_net(c: dict) -> float:
    """The delta-band book's result for one sold option hedged with the delta band, % of F0."""
    pnl, _, _ = costs.band_hedge(c["F"], c["t"], c["K"], c["T"], data.R, c["vol"], c["kind"],
                                 c["settle"], costs.BANDS[c["kind"]])
    prem = float(bs.black76(c["F"][0], c["K"], c["T"], data.R, c["vol"], c["kind"]))
    opt = costs.option_cost(-1.0, prem) * math.exp(data.R * c["T"])
    return 100 * (pnl - opt) / c["F"][0]


def per_month(cases: list[dict]) -> dict:
    """Per month; cases are (call, put) pairs on one path."""
    book = np.array([option_net(c) for c in cases])
    cases = cases[::2]
    r = [np.diff(np.log(c["F"])) for c in cases]
    return {"realised vol %": np.array([100 * math.sqrt((x**2).mean() * 252) for x in r]),
            "worst day %": np.array([100 * x.min() for x in r]),
            "band book % of F": book[0::2] + book[1::2],
            "_returns": r}


def compare(real: list[dict], sims: list[dict], q=(5, 95)) -> dict:
    """Real median vs the band of medians over groups of as many simulated months as real ones."""
    a, b = per_month(real), per_month(sims)
    n = len(a["_returns"])
    g = len(b["_returns"]) // n
    out = {}
    for s in STATS:
        if s in POOLED:
            f = POOLED[s]
            rv = f(np.concatenate(a["_returns"]))
            meds = np.array([f(np.concatenate(b["_returns"][i * n:(i + 1) * n])) for i in range(g)])
        else:
            rv = float(np.median(a[s]))
            meds = np.median(b[s][: g * n].reshape(g, n), axis=1)
        lo, mid, hi = np.percentile(meds, [q[0], 50, q[1]])
        out[s] = {"real": rv, "lo": float(lo), "mid": float(mid), "hi": float(hi),
                  "match": bool(lo <= rv <= hi)}
    out["_groups"] = g
    return out


def worst_fall(x: np.ndarray) -> float:
    """Largest drop of the running sum of monthly results from its previous high (as
    delta-hedging-simulator's `verdict.summary`: highs counted from the first month, not from
    zero)."""
    run = np.cumsum(x)
    return float(-(run - np.maximum.accumulate(run)).min())


def choose(rows: list[dict]) -> dict:
    """The fixed rule (runs/choice-rule.md): among rows with mean > 0 and fall <= 24 x mean, the
    highest mean (equal to 3 decimals -> the smaller fall); if none qualify, the smallest fall."""
    ok = [r for r in rows if r["mean"] > 0 and r["fall"] <= 24 * r["mean"]]
    if not ok:
        return min(rows, key=lambda r: r["fall"])
    return min(ok, key=lambda r: (-round(r["mean"], 3), r["fall"]))
