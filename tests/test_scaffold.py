import math

import numpy as np
import pandas as pd
import pytest

from dh import bs, costs, data
from dh.site import build_html


def test_test_months_are_refused():
    with pytest.raises(ValueError, match="once-only"):
        data.in_zone(pd.Timestamp("2022-03-31"), "test")
    with pytest.raises(ValueError):
        data.in_zone(pd.Timestamp("2016-03-31"), "all")
    assert data.in_zone(pd.Timestamp("2016-03-31"), "validation")
    assert not data.in_zone(pd.Timestamp("2021-01-29"), "validation")


def test_lake_dir_must_be_set(monkeypatch):
    monkeypatch.delenv("DH_LAKE_DIR", raising=False)
    with pytest.raises(RuntimeError, match="DH_LAKE_DIR"):
        data.lake_dir()


def test_put_call_parity_and_delta():
    F, K, T, r, v = 100.0, 95.0, 30 / 365, 0.065, 0.15
    c, p = bs.black76(F, K, T, r, v, "call"), bs.black76(F, K, T, r, v, "put")
    assert math.isclose(c - p, math.exp(-r * T) * (F - K), rel_tol=1e-12)
    dc, dp = bs.delta(F, K, T, r, v, "call"), bs.delta(F, K, T, r, v, "put")
    assert math.isclose(dc - dp, math.exp(-r * T), rel_tol=1e-12)


def test_trade_cost_sides():
    buy, sell = costs.trade_cost(1.0, 20000.0), costs.trade_cost(-1.0, 20000.0)
    assert sell > buy > costs.ORDER  # STT only on sales
    assert costs.trade_cost(0, 20000.0) == 0.0


def test_band_hedge_flat_path_keeps_premium_minus_one_trade():
    F = np.full(21, 100.0)
    t = np.linspace(0, 20 / 365, 21)
    T, r, v = t[-1], 0.0, 0.15
    pnl, cost, trades = costs.band_hedge(F, t, 100.0, T, r, v, "call", 100.0, 0.03)
    prem = float(bs.black76(100.0, 100.0, T, r, v, "call"))
    assert trades == 1  # delta of an ATM option barely moves on a flat path
    assert math.isclose(pnl, prem - cost, rel_tol=1e-12)


def test_page_builds():
    html = build_html()
    assert "Deep hedging lab" in html and "Method and caveats" in html
