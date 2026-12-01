"""Black-76 price and delta of a European option on a forward (copied from
delta-hedging-simulator's dhs/sim.py).

F forward (futures) price, K strike, T years to expiry (calendar days / 365), r continuously
compounded rate a year, sigma volatility a year, kind "call" or "put".
"""

import numpy as np
from scipy.stats import norm


def _kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _d1(F, K, T, sigma):
    return (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))


def black76(F, K, T, r, sigma, kind="call"):
    """Black-76 price of a European option on a forward F."""
    _kind(kind)
    d1 = _d1(F, K, T, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    df = np.exp(-r * T)
    if kind == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def delta(F, K, T, r, sigma, kind="call"):
    """dPrice/dF: the number of futures that hedge one option (negative for a put)."""
    _kind(kind)
    return np.exp(-r * T) * (norm.cdf(_d1(F, K, T, sigma)) - (kind == "put"))
