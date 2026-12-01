import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from dh import check, costs, net


def test_dated_stt_follows_the_schedule():
    f, o = costs.fut_stt, costs.opt_stt
    assert f(pd.Timestamp("2023-03-31")) == 0.0001 and o(pd.Timestamp("2023-03-31")) == 0.0005
    assert f(pd.Timestamp("2023-04-01")) == 0.000125 and o(pd.Timestamp("2023-04-01")) == 0.000625
    assert f(pd.Timestamp("2024-10-01")) == 0.0002 and o(pd.Timestamp("2024-10-01")) == 0.001
    now = pd.Timestamp("2026-04-01")
    assert f(now) == costs.STT and o(now) == costs.OPT_STT


def test_dated_cost_with_todays_rate_equals_the_2026_cost():
    units = torch.tensor([0.3, -0.2, 0.0], dtype=torch.float64)
    F = torch.full((3,), 20000.0, dtype=torch.float64)
    sell = torch.full((3, 5), costs.RATE_SELL, dtype=torch.float64)
    assert torch.allclose(net.dated_cost(sell)(units, F, 2), net.trade_cost_t(units, F))
    cheap = net.dated_cost(sell - costs.STT + 0.0001)(units, F, 2)
    assert cheap[1] < net.trade_cost_t(units, F)[1] and cheap[0] == net.trade_cost_t(units, F)[0]


def test_block_bootstrap_p():
    rng = np.random.default_rng(0)
    assert check.block_p(1.0 + rng.normal(0, 0.5, 70)) < 0.001
    centred = rng.normal(0, 1, 70)
    centred -= centred.mean()
    assert 0.4 < check.block_p(centred) < 0.6


def test_guard_refuses_anything_but_a_pending_check(tmp_path):
    w = {"call": {"x": 1}, "put": {"x": 2}}
    sha = hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()
    f = tmp_path / "check.json"
    f.write_text(json.dumps({"status": "pending", "weights_sha256": sha}))
    check.claim(f, w)
    assert json.loads(f.read_text())["status"] == "running"
    with pytest.raises(RuntimeError):
        check.claim(f, w)  # second run
    f.write_text(json.dumps({"status": "pending", "weights_sha256": "0" * 64}))
    with pytest.raises(RuntimeError):
        check.claim(f, w)  # weights changed


def test_loaded_networks_are_exactly_the_exported_ones():
    torch.manual_seed(0)
    a = net.Hedger("put")
    w = net.export(a)
    b = check.load_net("put", w)
    assert net.export(b) == w
