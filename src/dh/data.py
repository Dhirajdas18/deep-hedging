"""Real NIFTY option months (copied from delta-hedging-simulator's dhs/real.py: svi_vol, load,
month_ends, forward_path, month_cases), with a zone guard.

Each month-end, the sold options are the monthly expiry 20-45 days out: an at-the-money call and a
95% put at their SVI implied volatilities, with the expiry's forward on every trading day to
settlement. Set DH_IV_DIR to implied-vol-surface (default ~/quant-learn/implied-vol-surface) and
DH_LAKE_DIR to the local NSE lake holding market.parquet (NIFTY's daily close).

Zones: "validation" = month-ends 2015-2020 (choosing the hedge); "test" = 2021 onward, scored once
in the final check and refused everywhere else.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

R = 0.065
TEST_START = pd.Timestamp("2021-01-01")
VALIDATION = (pd.Timestamp("2015-01-01"), pd.Timestamp("2020-12-31"))


def iv_dir() -> Path:
    return Path(os.environ.get("DH_IV_DIR", Path.home() / "quant-learn" / "implied-vol-surface"))


def lake_dir() -> Path:
    d = os.environ.get("DH_LAKE_DIR")
    if not d:
        raise RuntimeError("set DH_LAKE_DIR to the folder holding market.parquet")
    return Path(d)


def svi_vol(row, k):
    w = row["a"] + row["b"] * (row["rho"] * (k - row["m"]) + math.sqrt((k - row["m"]) ** 2
                                                                         + row["sigma"] ** 2))
    return math.sqrt(max(w, 1e-12) / row["T"])


def nifty_close() -> pd.Series:
    return pd.read_parquet(lake_dir() / "market.parquet").set_index("date")["nifty"].dropna()


def load():
    """(converged SVI table, NIFTY close) from the local data."""
    svi = pd.read_parquet(iv_dir() / "data" / "derived" / "svi_daily.parquet")
    return svi[svi["converged"]], nifty_close()


def month_ends(svi: pd.DataFrame) -> list:
    dates = pd.DatetimeIndex(sorted(svi["date"].unique()))
    return list(pd.Series(dates, index=dates).groupby([dates.year, dates.month]).max())


def forward_path(rows: pd.DataFrame, nifty: pd.Series, d0, expiry):
    """The expiry's forward on every NIFTY trading day from d0 to the day before settlement:
    the SVI slice's forward where it exists, else NIFTY's close times the forward/close ratio of
    the last day that had both. Settlement is NIFTY's close on the last trading day on or before
    the listed expiry. Returns (dates, F, settle date, settle price, days filled) or None."""
    settle_day = nifty.index[nifty.index <= expiry]
    if len(settle_day) == 0 or d0 not in nifty.index:
        return None
    sd = settle_day[-1]
    days = nifty.index[(nifty.index >= d0) & (nifty.index < sd)]
    f = rows.set_index("date")["F"]
    if len(days) < 8 or d0 not in f.index:
        return None
    F, filled, ratio = [], 0, f.loc[d0] / nifty.loc[d0]
    for d in days:
        if d in f.index:
            F.append(float(f.loc[d]))
            ratio = f.loc[d] / nifty.loc[d]
        else:
            F.append(float(nifty.loc[d] * ratio))
            filled += 1
    return days, np.array(F), sd, float(nifty.loc[sd]), filled


def in_zone(d0, zone: str) -> bool:
    if zone == "test":
        raise ValueError("the test months (2021 onward) are scored only by the once-only check")
    if zone != "validation":
        raise ValueError(f"zone must be 'validation', got {zone!r}")
    return VALIDATION[0] <= d0 <= VALIDATION[1]


def month_cases(zone: str = "validation", strikes=(("call", 1.0), ("put", 0.95))) -> list[dict]:
    """Each month-end's sold options in `zone`, with the forward path to expiry."""
    svi, nifty = load()
    svi = svi[svi["date"] < TEST_START]
    nifty = nifty[nifty.index < TEST_START]
    dates = [d0 for d0 in month_ends(svi) if in_zone(d0, zone)]
    return _cases(svi, nifty, dates, strikes, TEST_START)


def test_cases(guard, strikes=(("call", 1.0), ("put", 0.95))) -> list[dict]:
    """The 2021-onward months, for the once-only check only: `guard` must be the rule returned by
    `check.claim` (status "running"). A month counts only if it settles on or before the last
    NIFTY close in the data."""
    if not isinstance(guard, dict) or guard.get("status") != "running":
        raise ValueError("the test months are scored only by the once-only check")
    svi, nifty = load()
    dates = [d0 for d0 in month_ends(svi) if d0 >= TEST_START]
    return _cases(svi, nifty, dates, strikes, nifty.index[-1] + pd.Timedelta(days=1))


def _cases(svi, nifty, dates, strikes, end) -> list[dict]:
    """Options sold at each date in `dates` whose expiry is before `end`."""
    out = []
    for d0 in dates:
        g = svi[(svi["date"] == d0) & svi["monthly"] & svi["days"].between(20, 45)]
        if g.empty:
            continue
        s0 = g.sort_values("days").iloc[0]
        exp = s0["expiry"]
        if exp >= end:  # settles outside the zone (or beyond the data)
            continue
        fp = forward_path(svi[(svi["expiry"] == exp) & (svi["date"] >= d0)], nifty, d0, exp)
        if fp is None:
            continue
        days, F, sd, settle, filled = fp
        T = float(s0["T"])
        t = ((days - d0).days / 365).to_numpy()
        for kind, m in strikes:
            K = float(s0["F"]) * m
            out.append({"date": d0, "expiry": exp, "kind": kind, "moneyness": m,
                        "F": np.r_[F, settle], "t": np.r_[t, T], "T": T, "K": K,
                        "vol": svi_vol(s0, math.log(K / s0["F"])), "settle": settle,
                        "filled": filled})
    return out
