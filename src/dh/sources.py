"""The two training sources: months the network learns on, never real months it is judged on.

Both are fitted on NIFTY's daily close from 2007-09-17 to 2014-12-31 only (before the 2015-2020
validation months), and both copy each real validation month's terms (strike, days, sold vol,
calendar times) so the network meets the options it will hedge.

- A, `simulate_garch`: GJR-GARCH(1,1) with Hansen skewed-t shocks fitted to daily log returns
  (`arch`, zero mean). Each month starts at the variance of NIFTY's last 20 days before the sale
  (known that day), then follows the fitted model.
- B, `bootstrap`: 5-day blocks of real daily log returns, joined until the month is long enough;
  real volatility kept (not rescaled).
In both, every step is shifted so the forward has no drift: E[F(t+1)/F(t)] = 1 across draws, so the
network cannot profit by taking a view on direction.

NIFTY before the lake's first day (2013-02-08) comes from Yahoo Finance (^NSEI), cached in
data/nifty_yf.parquet; on the 457 overlapping days to 2014 it matches the lake to 5e-8.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import SkewStudent

from dh import data

FIT_START, FIT_END = pd.Timestamp("2007-09-17"), pd.Timestamp("2014-12-31")
CACHE = Path("data/nifty_yf.parquet")


def _yahoo() -> pd.Series:
    if CACHE.exists():
        return pd.read_parquet(CACHE)["close"]
    import yfinance as yf

    for _ in range(5):
        y = yf.download("^NSEI", start="2007-09-01", end="2015-01-01", threads=False,
                        progress=False, auto_adjust=False)
        if len(y):
            break
        time.sleep(3)
    else:
        raise RuntimeError("Yahoo Finance returned no NIFTY data")
    s = y["Close"].squeeze().dropna()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    s.rename("close").to_frame().to_parquet(CACHE)
    return s


def splice(yahoo: pd.Series, lake: pd.Series) -> pd.Series:
    """Yahoo before the lake's first day, the lake from then; only the fit window."""
    lake = lake.copy()
    lake.index = pd.DatetimeIndex(lake.index)
    s = pd.concat([yahoo[yahoo.index < lake.index.min()], lake]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s[(s.index >= FIT_START) & (s.index <= FIT_END)]


def nifty_history() -> pd.Series:
    return splice(_yahoo(), data.nifty_close())


def log_returns(close: pd.Series) -> pd.Series:
    """Close-to-close log returns between consecutive trading days (a missing day is skipped,
    never filled with a zero return)."""
    return np.log(close).diff().dropna()


def fit_garch(r: pd.Series) -> dict:
    """GJR-GARCH(1,1), zero mean, skewed-t, on daily log returns (fitted in %)."""
    if r.index.max() > FIT_END:
        raise ValueError("the sources are fitted on NIFTY before 2015 only")
    res = arch_model(100 * r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="skewt").fit(disp="off")
    p = res.params
    return {"omega": p["omega"] / 1e4, "alpha": p["alpha[1]"], "gamma": p["gamma[1]"],
            "beta": p["beta[1]"], "eta": p["eta"], "lam": p["lambda"],
            "loglik": float(res.loglikelihood), "n": len(r)}


def _months(cases, steps_r, idx) -> list[dict]:
    """Path j copies real month idx[j]: its call and put (cases 2m, 2m+1) on the same path, as in
    the real book."""
    out = []
    for j, m in enumerate(idx):
        for c in cases[2 * m: 2 * m + 2]:
            n = len(c["F"]) - 1
            F = c["F"][0] * np.exp(np.r_[0.0, np.cumsum(steps_r[j, :n])])
            out.append({**c, "F": F, "settle": float(F[-1])})
    return out


def _pairs(cases) -> int:
    """Number of months; cases come as (call, put) pairs on one path, as from month_cases."""
    if len(cases) % 2 or any(not np.array_equal(cases[i]["F"], cases[i + 1]["F"])
                             for i in range(0, len(cases), 2)):
        raise ValueError("cases must come in (call, put) pairs sharing one path")
    return len(cases) // 2


def _no_drift(x: np.ndarray) -> np.ndarray:
    """Shift each step so the mean of exp(return) across draws is 1."""
    return x - np.log(np.exp(x).mean(axis=0, keepdims=True))


def simulate_garch(params: dict, cases: list[dict], sigma0: np.ndarray, n: int,
                   seed: int) -> list[dict]:
    """n paths (2n option cases); path j copies real month idx[j] and starts at the daily
    variance sigma0 of that month's call (sigma0 is per case, as cases)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(_pairs(cases), size=n)
    steps = max(len(c["F"]) for c in cases) - 1
    shocks = SkewStudent().ppf(rng.uniform(size=(n, steps)), [params["eta"], params["lam"]])
    var = np.asarray(sigma0, float)[2 * idx] ** 2
    x = np.empty((n, steps))
    for k in range(steps):
        x[:, k] = np.sqrt(var) * shocks[:, k]
        var = (params["omega"] + (params["alpha"] + params["gamma"] * (x[:, k] < 0)) * x[:, k] ** 2
               + params["beta"] * var)
    return _months(cases, _no_drift(x), idx)


def bootstrap(r: pd.Series, cases: list[dict], n: int, seed: int, block: int = 5) -> list[dict]:
    """n paths (2n option cases) built from random contiguous `block`-day runs of the real
    returns r."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(_pairs(cases), size=n)
    steps = max(len(c["F"]) for c in cases) - 1
    v = r.to_numpy()
    k = -(-steps // block)
    starts = rng.integers(len(v) - block + 1, size=(n, k))
    x = v[starts[:, :, None] + np.arange(block)].reshape(n, k * block)[:, :steps]
    return _months(cases, _no_drift(x), idx)


def hist20(close: pd.Series, d0) -> float:
    """Daily volatility of NIFTY's last 20 log returns up to and including d0."""
    r = log_returns(close[close.index <= d0]).iloc[-20:]
    return float(np.sqrt((r**2).mean()))


def gbm(cases: list[dict], n: int, seed: int) -> list[dict]:
    """2n Black-Scholes option months: draw j copies a real month; its call and its put each move
    at their own sold vol (same shocks), with no drift (calendar time, as Black-76 prices it), so
    the Black-76 delta at the sold vol is the textbook hedge for both."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(_pairs(cases), size=n)
    steps = max(len(c["F"]) for c in cases) - 1
    z = rng.standard_normal((n, steps))
    out = []
    for j, m in enumerate(idx):
        for c in cases[2 * m: 2 * m + 2]:
            dt = np.diff(c["t"])
            s = c["vol"] * np.sqrt(dt)
            F = c["F"][0] * np.exp(np.r_[0.0, np.cumsum(s * z[j, : len(dt)] - 0.5 * s**2)])
            out.append({**c, "F": F, "settle": float(F[-1])})
    return out
