import numpy as np
import torch

from dh import bs, costs, net

R = 0.065


def _month(days=20, seed=0, kind="call", vol=0.15, m=1.0):
    rng = np.random.default_rng(seed)
    d = np.cumsum(np.r_[0, rng.integers(1, 4, days - 1)])
    t = np.r_[d, d[-1] + 2] / 365
    F = 20000 * np.exp(np.r_[0, np.cumsum(rng.normal(0, 0.01, days))])
    return {"kind": kind, "F": F, "t": t, "T": t[-1], "K": F[0] * m, "vol": vol, "settle": F[-1]}


def test_features_use_nothing_after_the_close():
    a, b2 = _month(seed=1), _month(seed=1)
    b2["F"] = b2["F"].copy()
    b2["F"][8:] *= 1.07
    ba, bb = net.batch([a], np.array([0.01])), net.batch([b2], np.array([0.01]))
    held = torch.zeros(1)
    for k in range(8):
        assert torch.equal(net.features(ba, k, held), net.features(bb, k, held))
    assert not torch.equal(net.features(ba, 8, held), net.features(bb, 8, held))


def test_torch_pnl_matches_numpy_band_hedge_without_costs():
    for kind, m in (("call", 1.0), ("put", 0.95)):
        c = _month(seed=2, kind=kind, m=m)
        pnl_np, cost_np, _ = costs.band_hedge(c["F"], c["t"], c["K"], c["T"], R, c["vol"], kind,
                                              c["settle"], 0.0)
        b = net.batch([c], np.array([0.01]), dtype=torch.float64)
        p, _ = net.pnl(b, net.bs_delta)
        assert np.isclose(float(p[0]), pnl_np + cost_np, rtol=0, atol=1e-8)


def test_padding_after_settlement_changes_nothing():
    short, long = _month(days=15, seed=3), _month(days=25, seed=4)
    alone = net.pnl(net.batch([short], np.array([0.01]), dtype=torch.float64), net.bs_delta)[0]
    both = net.pnl(net.batch([short, long], np.array([0.01, 0.01]), dtype=torch.float64),
                   net.bs_delta)[0]
    assert torch.allclose(alone[0], both[0], atol=1e-10)


def test_seeded_training_is_reproducible_and_bounded():
    cases = [_month(seed=s) for s in range(64)]
    b = net.batch(cases, np.full(64, 0.01))
    w1 = net.export(net.train(b, "call", epochs=2, batch_size=32))
    w2 = net.export(net.train(b, "call", epochs=2, batch_size=32))
    assert w1 == w2
    put = net.Hedger("put")
    out = put(torch.randn(100, net.N_IN))
    assert (out <= 0).all() and (out >= -1).all()


def test_vol_path_starts_at_hist20_and_rolls():
    F = 100 * np.exp(np.r_[0, np.cumsum(np.full(30, 0.02))])
    v = net._vol_path(F, 0.01)
    assert np.isclose(v[0], 0.01) and np.isclose(v[25], 0.02)
    assert np.isclose(v[1], np.sqrt((19 * 0.01**2 + 0.02**2) / 20))
    assert bs.delta(100.0, 100.0, 0.1, R, 0.2, "call") > 0  # sanity of the import


def test_a_network_without_costs_ignores_the_hedge_held():
    m = net.Hedger("put", use_held=False)
    x = torch.randn(50, net.N_IN)
    y = x.clone()
    y[:, 4] = torch.rand(50) - 1
    with torch.no_grad():
        assert torch.equal(m(x), m(y))
    assert net.export(m)["scale"][4] == 0.0
    assert net.Hedger("put").scale[4] != 0.0


def test_torch_trade_cost_matches_numpy():
    u = torch.tensor([0.3, -0.2, 0.0], dtype=torch.float64)
    F = torch.tensor([20000.0, 21000.0, 22000.0], dtype=torch.float64)
    got = net.trade_cost_t(u, F)
    want = [costs.trade_cost(0.3, 20000.0), costs.trade_cost(-0.2, 21000.0), 0.0]
    assert np.allclose(got.numpy(), want, rtol=0, atol=1e-12)


def test_torch_band_with_costs_matches_numpy_band_hedge():
    for kind, m, h in (("call", 1.0, 0.03), ("put", 0.95, 0.01), ("call", 1.0, 0.0)):
        c = _month(seed=7, kind=kind, m=m)
        want, cost, _ = costs.band_hedge(c["F"], c["t"], c["K"], c["T"], R, c["vol"], kind,
                                         c["settle"], h)
        b = net.batch([c], np.array([0.01]), dtype=torch.float64)
        p, paid = net.pnl(b, net.band(h), net.trade_cost_t)
        assert np.isclose(float(p[0]), want, rtol=0, atol=1e-8)
        assert np.isclose(float(paid[0]), cost, rtol=0, atol=1e-8)


def test_mean_variance_rewards_a_higher_mean():
    b = {"F": torch.full((4, 2), 100.0)}
    lo = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loss = net.mean_variance(1.0)
    assert loss(lo + 0.5, b) < loss(lo, b)
    assert torch.isclose(loss(lo, b), -lo.mean() + 0.5 * lo.var())


def test_expected_shortfall_is_the_mean_of_the_worst_tail():
    b = {"F": torch.full((20, 2), 100.0)}
    p = torch.arange(20, dtype=torch.float64) - 5  # results -5 .. 14 (% of F0 = p here)
    assert torch.isclose(net.expected_shortfall(0.9)(p, b), torch.tensor(4.5, dtype=p.dtype))
    assert torch.isclose(net.expected_shortfall(0.95)(p, b), torch.tensor(5.0, dtype=p.dtype))


def test_every_risk_measure_is_cash_invariant():
    b = {"F": torch.full((500, 2), 100.0)}
    p = torch.randn(500, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    for loss in (net.mean_variance(4.0), net.expected_shortfall(0.95), net.entropic(4.0)):
        assert torch.isclose(loss(p + 0.3, b), loss(p, b) - 0.3)


def test_entropic_matches_mean_variance_for_a_normal_result():
    b = {"F": torch.full((400_000, 2), 100.0)}
    g = torch.Generator().manual_seed(2)
    p = 0.2 + 0.5 * torch.randn(400_000, generator=g, dtype=torch.float64)
    assert abs(float(net.entropic(2.0)(p, b) - net.mean_variance(2.0)(p, b))) < 5e-3

