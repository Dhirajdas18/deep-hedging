import numpy as np
import pandas as pd
import pytest

from dh import sources


def _cases(n=4, days=22):
    """n months, each a call and a put on one path (as month_cases)."""
    t = np.linspace(0, days * 1.4 / 365, days + 1)
    return [{"date": pd.Timestamp("2016-01-29") + pd.offsets.MonthEnd(i), "kind": kind,
             "F": np.full(days + 1, 100.0 + i), "t": t, "T": t[-1], "K": (100.0 + i) * m,
             "vol": 0.15, "settle": 100.0 + i}
            for i in range(n) for kind, m in (("call", 1.0), ("put", 0.95))]


PARAMS = {"omega": 2e-6, "alpha": 0.02, "gamma": 0.1, "beta": 0.88, "eta": 8.0, "lam": -0.1}


def test_fit_refuses_returns_after_2014():
    r = pd.Series(0.001, index=pd.bdate_range("2014-06-02", "2015-02-27"))
    with pytest.raises(ValueError, match="before 2015"):
        sources.fit_garch(r)


def test_splice_keeps_fit_window_and_prefers_lake():
    y = pd.Series(1.0, index=pd.bdate_range("2007-01-01", "2014-12-31"))
    lake = pd.Series(2.0, index=pd.bdate_range("2013-02-08", "2016-12-30"))
    s = sources.splice(y, lake)
    assert s.index.min() == sources.FIT_START and s.index.max() <= sources.FIT_END
    assert (s[s.index >= "2013-02-08"] == 2.0).all() and (s[s.index < "2013-02-08"] == 1.0).all()


def test_missing_days_are_not_zero_returns():
    close = pd.Series([100.0, 101.0, 103.0], index=pd.to_datetime(["2010-01-04", "2010-01-05",
                                                                  "2010-01-08"]))
    r = sources.log_returns(close)
    assert len(r) == 2 and (r != 0).all()


def test_simulated_months_have_no_drift_and_are_seeded():
    cases = _cases()
    a = sources.simulate_garch(PARAMS, cases, np.full(8, 0.01), 20000, seed=7)
    b = sources.simulate_garch(PARAMS, cases, np.full(8, 0.01), 20000, seed=7)
    assert all(np.array_equal(x["F"], y["F"]) for x, y in zip(a[:50], b[:50], strict=True))
    growth = np.array([m["F"][-1] / m["F"][0] for m in a])
    assert abs(growth.mean() - 1) < 2e-3
    assert all(len(m["F"]) == len(cases[0]["F"]) and m["F"][0] == m["F"][0] for m in a[:10])


def test_bootstrap_uses_contiguous_real_blocks():
    r = pd.Series(np.arange(1, 301) * 1e-4)  # distinct values reveal positions
    m = sources.bootstrap(r, _cases(), 50, seed=3, block=5)
    X = np.array([np.diff(np.log(x["F"])) for x in m])
    # the drift shift is per step, the same for every draw, so it cancels between draws: within
    # a first block each draw's returns rise by exactly one real day (1e-4)
    d = np.diff(X[:, :5], axis=1)
    assert np.allclose(d - d[0], 0, atol=1e-12)
    raw = X - X[0]  # differences between draws are differences of real values
    assert np.allclose(raw / 1e-4, np.round(raw / 1e-4), atol=1e-6)
    assert np.allclose(np.exp(X).mean(axis=0), 1, atol=1e-12)  # each day's growth averages 1


def test_call_and_put_share_one_simulated_path():
    cases = _cases()
    for m in (sources.simulate_garch(PARAMS, cases, np.full(8, 0.01), 50, seed=1),
              sources.bootstrap(pd.Series(np.linspace(-0.01, 0.01, 300)), cases, 50, seed=1)):
        assert len(m) == 100
        for c, p in zip(m[0::2], m[1::2], strict=True):
            assert (c["kind"], p["kind"]) == ("call", "put") and np.array_equal(c["F"], p["F"])
    with pytest.raises(ValueError, match="pairs"):
        sources.bootstrap(pd.Series(np.zeros(300)), cases[:3], 5, seed=1)


def test_gbm_months_are_martingales_at_the_sold_vol():
    cases = _cases(days=22)
    m = sources.gbm(cases, 20000, seed=5)
    calls = m[0::2]
    g = np.array([c["F"][-1] / c["F"][0] for c in calls])
    assert abs(g.mean() - 1) < 2e-3
    r = np.array([np.diff(np.log(c["F"])) for c in calls])
    dt = np.diff(cases[0]["t"])
    assert np.isclose(r.var(axis=0).mean() / dt.mean(), 0.15**2, rtol=0.03)


def test_gbm_moves_each_option_at_its_own_sold_vol():
    cases = _cases(days=22)
    for c in cases[1::2]:
        c["vol"] = 0.25  # puts sold at a higher vol than calls
    m = sources.gbm(cases, 20000, seed=6)
    dt = np.diff(cases[0]["t"]).mean()
    for kind, vol in (("call", 0.15), ("put", 0.25)):
        r = np.array([np.diff(np.log(c["F"])) for c in m if c["kind"] == kind])
        assert np.isclose(r.var(axis=0).mean() / dt, vol**2, rtol=0.03)


def test_worst_fall_matches_the_running_sum_drawdown():
    from dh import months

    x = np.array([1.0, -2.0, 0.5, -1.0, 3.0, -0.5])
    # running sum 1, -1, -0.5, -1.5, 1.5, 1.0: worst drop from a high is 1 -> -1.5 = 2.5
    assert months.worst_fall(x) == 2.5


def test_choice_rule_keeps_qualifiers_then_highest_mean():
    from dh import months

    rows = [{"name": "a", "mean": 0.10, "fall": 1.0},   # qualifies (1.0 <= 2.4)
            {"name": "b", "mean": 0.20, "fall": 5.0},   # higher mean, fall > 4.8: out
            {"name": "c", "mean": 0.10, "fall": 0.5},   # ties a to 3 decimals, smaller fall
            {"name": "d", "mean": -0.1, "fall": 0.1}]   # loses money: out
    assert months.choose(rows)["name"] == "c"
    none = [{"name": "a", "mean": -0.1, "fall": 3.0}, {"name": "b", "mean": 0.01, "fall": 2.0}]
    assert months.choose(none)["name"] == "b"  # nobody qualifies: smallest fall
