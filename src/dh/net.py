"""Deep hedging: a small network maps what is known at each close to a futures hedge, trained by
minimising a risk measure of the hedged P&L over many months (Buehler, Gonon, Teichmann, Wood 2019).

Inputs at close k (computed the same way on simulated months, real months and in the browser):
years to expiry x 12, log(F/K), the sold vol, the trailing 20-day vol of the forward (days before
the sale taken at the month's hist20), and the hedge held. Output: call hedge in [0, 1] (sigmoid),
put hedge in [-1, 0]. One network per option type.

P&L per unit of NIFTY, valued at expiry (as `costs.band_hedge`):
    prem e^{rT} - payoff + sum_k d_k (F_{k+1} - F_k) e^{r(T - t_{k+1})} - costs
Months are padded to the longest with F held at the settlement price, which adds nothing.
"""

import math

import numpy as np
import torch
from torch import nn

from dh import bs, costs, data

N_IN = 5
SCALE = (1.0, 10.0, 5.0, 5.0, 1.0)  # brings the inputs to similar sizes before the first layer


def _vol_path(F: np.ndarray, h20: float) -> np.ndarray:
    """Trailing 20-day vol (daily) known at each close k of a path (k = 0 is the sale day)."""
    r2 = np.r_[0.0, np.diff(np.log(F)) ** 2]
    out = np.empty(len(F))
    for k in range(len(F)):
        recent = r2[max(1, k - 19): k + 1] if k else np.empty(0)
        out[k] = math.sqrt(((20 - len(recent)) * h20**2 + recent.sum()) / 20)
    return out


def batch(cases: list[dict], h20: np.ndarray, r: float = data.R, dtype=torch.float32) -> dict:
    """Tensors for a list of months of one option type, padded to the longest."""
    L = max(len(c["F"]) for c in cases)
    n = len(cases)
    F, t, V = np.empty((n, L)), np.empty((n, L)), np.empty((n, L))
    for i, c in enumerate(cases):
        m = len(c["F"])
        F[i, :m], F[i, m:] = c["F"], c["F"][-1]
        t[i, :m], t[i, m:] = c["t"], c["T"]
        v = _vol_path(np.asarray(c["F"], float), h20[i])
        V[i, :m], V[i, m:] = v, v[-1]
    T = np.array([c["T"] for c in cases])
    K = np.array([c["K"] for c in cases])
    vol = np.array([c["vol"] for c in cases])
    kinds = {c["kind"] for c in cases}
    if len(kinds) != 1:
        raise ValueError("a batch holds one option type")
    kind = kinds.pop()
    prem = bs.black76(F[:, 0], K, T, r, vol, kind)
    pay = np.maximum(F[:, -1] - K, 0) if kind == "call" else np.maximum(K - F[:, -1], 0)
    x = lambda a: torch.as_tensor(a, dtype=dtype)  # noqa: E731
    return {"F": x(F), "t": x(t), "T": x(T), "K": x(K), "vol": x(vol), "V": x(V),
            "prem": x(prem), "pay": x(pay), "r": r, "kind": kind}


def features(b: dict, k: int, held: torch.Tensor) -> torch.Tensor:
    """What is known at close k: nothing from later closes."""
    return torch.stack([12 * (b["T"] - b["t"][:, k]), torch.log(b["F"][:, k] / b["K"]), b["vol"],
                        b["V"][:, k] * math.sqrt(252), held], dim=1)


class Hedger(nn.Module):
    def __init__(self, kind: str, width: int = 32, use_held: bool = True):
        super().__init__()
        self.sign = 1.0 if kind == "call" else -1.0
        # without costs the hedge held carries no information: its input weight is zero
        self.scale = SCALE[:4] + ((SCALE[4] if use_held else 0.0),)
        self.body = nn.Sequential(nn.Linear(N_IN, width), nn.SiLU(), nn.Linear(width, width),
                                  nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.tensor(self.scale, dtype=x.dtype)
        return self.sign * torch.sigmoid(self.body(x)).squeeze(-1)


def pnl(b: dict, hedge, cost=None, trades: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Hedged P&L (Rs per unit, at expiry) and costs paid, for a network or a function
    hedge(b, k, held) -> tensor. `cost(units, F, k)` is the cost of a trade at close k; None =
    no costs. If a list is given as `trades`, the number of trades per month is appended to it."""
    F, t, T, r = b["F"], b["t"], b["T"], b["r"]
    held = torch.zeros_like(F[:, 0])
    gain, paid = torch.zeros_like(held), torch.zeros_like(held)
    n_trades = torch.zeros_like(held)
    for k in range(F.shape[1] - 1):
        new = hedge(features(b, k, held)) if isinstance(hedge, nn.Module) else hedge(b, k, held)
        live = (t[:, k] < T).to(F.dtype)  # after settlement nothing trades
        new = live * new + (1 - live) * held
        n_trades = n_trades + (new != held).to(F.dtype)
        if cost is not None:
            paid = paid + cost(new - held, F[:, k], k) * torch.exp(r * (T - t[:, k]))
        held = new
        gain = gain + held * (F[:, k + 1] - F[:, k]) * torch.exp(r * (T - t[:, k + 1]))
    if trades is not None:
        trades.append(n_trades)
    return b["prem"] * torch.exp(r * T) - b["pay"] + gain - paid, paid


def bs_delta(b: dict, k: int, held) -> torch.Tensor:
    """Black-76 delta at the sold vol (the textbook hedge)."""
    left = torch.clamp(b["T"] - b["t"][:, k], min=1e-8)
    d = bs.delta(b["F"][:, k].double().numpy(), b["K"].double().numpy(), left.double().numpy(),
                 b["r"], b["vol"].double().numpy(), b["kind"])
    return torch.as_tensor(d, dtype=b["F"].dtype)


def trade_cost_t(units: torch.Tensor, F: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """`costs.trade_cost` on tensors: proportional charges by side plus the order fee when
    anything trades (the fee has no gradient). k (the close) is unused: 2026 rates throughout."""
    rate = torch.where(units > 0, torch.full_like(F, costs.RATE_BUY),
                       torch.full_like(F, costs.RATE_SELL))
    return units.abs() * F * rate + costs.ORDER * (units != 0).to(F.dtype)


def dated_cost(sell: torch.Tensor):
    """`trade_cost_t` with the sell rate of each month and close taken from `sell` (n x closes),
    for charging each trade its own date's STT."""
    def cost(units: torch.Tensor, F: torch.Tensor, k: int) -> torch.Tensor:
        rate = torch.where(units > 0, torch.full_like(F, costs.RATE_BUY), sell[:, k])
        return units.abs() * F * rate + costs.ORDER * (units != 0).to(F.dtype)
    return cost


def band(h: float):
    """The delta band as a hedge function: trade to the Black-76 delta on the first day and
    whenever it has moved more than h from the hedge held (h = 0: every day)."""
    def hedge(b: dict, k: int, held: torch.Tensor) -> torch.Tensor:
        target = bs_delta(b, k, held)
        if k == 0:
            return target
        return torch.where((target - held).abs() > h, target, held)
    return hedge


def mean_variance(lam: float):
    """Loss = -mean + lam/2 * variance of the result in % of F0 (higher mean, less risk)."""
    def loss(p: torch.Tensor, b: dict) -> torch.Tensor:
        x = 100 * p / b["F"][:, 0]
        return -x.mean() + 0.5 * lam * x.var()
    return loss


def expected_shortfall(alpha: float):
    """Loss = average loss in the worst (1 - alpha) of months: -mean of the lowest results
    (% of F0). Taken on each training batch (1024 months at 95% -> the worst 51)."""
    def loss(p: torch.Tensor, b: dict) -> torch.Tensor:
        x = 100 * p / b["F"][:, 0]
        n = max(1, int(round((1 - alpha) * len(x))))
        return -torch.topk(x, n, largest=False).values.mean()
    return loss


def entropic(gamma: float):
    """Loss = (1/gamma) log E[exp(-gamma x)], x in % of F0; for a normal x it equals
    -mean + gamma/2 var."""
    def loss(p: torch.Tensor, b: dict) -> torch.Tensor:
        x = 100 * p / b["F"][:, 0]
        return (torch.logsumexp(-gamma * x, 0) - math.log(len(x))) / gamma
    return loss


def variance_loss(p: torch.Tensor, b: dict) -> torch.Tensor:
    return (100 * p / b["F"][:, 0]).var()


def train(b: dict, kind: str, loss=variance_loss, epochs: int = 100, batch_size: int = 1024,
          lr: float = 3e-3, seed: int = 20261201, cost=None) -> Hedger:
    """Adam with the step size decaying to zero along a cosine over all steps."""
    torch.manual_seed(seed)
    net = Hedger(kind, use_held=cost is not None)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = b["F"].shape[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * -(-n // batch_size))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=g).split(batch_size):
            sub = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in b.items()}
            p, _ = pnl(sub, net, cost)
            opt.zero_grad()
            loss(p, sub).backward()
            opt.step()
            sched.step()
    return net


def export(net: Hedger) -> dict:
    """Weights as plain lists, for the browser."""
    layers = [m for m in net.body if isinstance(m, nn.Linear)]
    return {"sign": net.sign, "scale": list(net.scale),
            "layers": [{"W": m.weight.detach().double().tolist(),
                        "b": m.bias.detach().double().tolist()} for m in layers]}
