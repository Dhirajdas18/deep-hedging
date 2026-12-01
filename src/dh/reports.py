"""`dh report <topic>`: each topic's numbers and charts, built from committed code only. Results
the lab needs are written to docs/data/<topic>.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dh import bs, data, plots

DOCS = Path("docs/data")
SEED_A, SEED_B, GROUPS = 1, 2, 200
LABELS = {"realised vol %": "Realised volatility over the month (% a year), median",
          "worst day %": "Worst day of the month (%), median",
          "band book % of F": "Call + put, delta band, after costs (% of NIFTY), median",
          "days over 3% (pooled share %)": "Days moving more than 3% (% of all days)",
          "excess kurtosis (pooled)": "Fat tails of daily moves (excess kurtosis, all days)"}


def _write(name: str, obj: dict) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def _cum(cases: list[dict], days: int) -> np.ndarray:
    """% move of the forward from the sale, by trading day (NaN after a month ends)."""
    out = np.full((len(cases), days + 1), np.nan)
    for i, c in enumerate(cases):
        x = 100 * (c["F"] / c["F"][0] - 1)
        out[i, : len(x)] = x
    return out


def report_months(out_dir: Path) -> dict:
    """The training months. Fit GJR-GARCH (skewed-t) on NIFTY 2007-09 to 2014-12; make 200
    simulated months per real 2015-2020 option month from it (A) and from 5-day blocks of the
    same returns (B); compare each statistic's real median with the 5-95% band of the median
    over 200 same-sized groups. Needs DH_LAKE_DIR and DH_IV_DIR."""
    from dh import months, sources

    close = sources.nifty_history()
    r = sources.log_returns(close)
    p = sources.fit_garch(r)
    cases = data.month_cases()
    nifty = data.nifty_close()
    nifty = nifty[nifty.index < data.TEST_START]
    s0 = np.array([sources.hist20(nifty, c["date"]) for c in cases])
    n = len(cases) // 2 * GROUPS  # simulated paths (months), each a call and a put
    src = {"A": sources.simulate_garch(p, cases, s0, n, SEED_A),
           "B": sources.bootstrap(r, cases, n, SEED_B)}
    cmp = {k: months.compare(cases, v) for k, v in src.items()}

    from arch.univariate import SkewStudent

    down = float(SkewStudent().cdf(np.array([0.0]), [p["eta"], p["lam"]])[0])
    pers = p["alpha"] + p["gamma"] * down + p["beta"]  # gamma counts on down days only
    res = {"fit": f"{len(r):,} daily returns {r.index.min():%Y-%m-%d} to {r.index.max():%Y-%m-%d}, "
                  f"volatility {100 * r.std() * np.sqrt(252):.1f}% a year",
           "GJR-GARCH": f"alpha {p['alpha']:.3f}, gamma (extra after falls) {p['gamma']:.3f}, "
                        f"beta {p['beta']:.3f}, persistence {pers:.4f} (down days "
                        f"{100 * down:.1f}%), long-run volatility "
                        f"{100 * np.sqrt(p['omega'] / (1 - pers) * 252):.1f}%; skewed-t shape "
                        f"{p['eta']:.1f}, skew {p['lam']:.3f}",
           "real months": f"{len(cases) // 2} month-ends 2015-2020 (a call and a put each); "
                          f"{n:,} simulated months per source in {GROUPS} groups"}
    for s in months.STATS:
        a, b = cmp["A"][s], cmp["B"][s]
        res[s] = (f"real {a['real']:.2f}; A {a['lo']:.2f} to {a['hi']:.2f} "
                  f"({'matches' if a['match'] else 'outside'}); B {b['lo']:.2f} to {b['hi']:.2f} "
                  f"({'matches' if b['match'] else 'outside'})")

    days = max(len(c["F"]) for c in cases) - 1
    real = _cum(cases[::2], days)  # one path per month (call and put share it)
    q = [5, 25, 50, 75, 95]
    bands = {k: np.nanpercentile(_cum(v[::2], days), q, axis=0) for k, v in src.items()}
    r2 = lambda a: np.where(np.isnan(a), None, np.round(a, 2)).tolist()  # noqa: E731
    _write("months", {
        "params": {k: float(v) for k, v in p.items()}, "n": n,
        "stats": {k: {s: v[s] for s in months.STATS} for k, v in cmp.items()},
        "dates": [f"{c['date']:%Y-%m}" for c in cases[::2]],
        "real": r2(real), "bands": {k: r2(v) for k, v in bands.items()}})

    # chart 1: where the months go, simulated bands vs real paths
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    x = np.arange(days + 1)
    names = {"A": "A: fitted GARCH", "B": "B: resampled 2007–14"}
    for ax, k in zip(axes, ("A", "B"), strict=True):
        for row in real:
            ax.plot(x, row, color=plots.MUTED, lw=0.6, alpha=0.5)
        b = bands[k]
        ax.plot(x, b[0], color=plots.SERIES[0], lw=1.6)
        ax.plot(x, b[4], color=plots.SERIES[0], lw=1.6)
        ax.plot(x, b[2], color=plots.SERIES[0], lw=1, ls="--")
        ax.set_title(names[k] + " (blue: 5%, median, 95%)", loc="left")
        ax.set_xlabel("trading days after the sale")
    axes[0].set_ylabel("NIFTY futures move since the sale (%)")
    fig.suptitle("Grey: the 71 real months 2015–2020", x=0.01, ha="left", fontsize=10)
    plots.save(fig, out_dir, "months")

    # chart 2: each statistic, real median vs each source's band
    fig, axes = plt.subplots(len(months.STATS), 1, figsize=(9, 7.5))
    for ax, s in zip(axes, months.STATS, strict=True):
        for y, k in ((1, "A"), (0, "B")):
            v = cmp[k][s]
            ax.plot([v["lo"], v["hi"]], [y, y], color=plots.SERIES[0 if k == "A" else 1], lw=6,
                    solid_capstyle="butt")
        ax.plot([cmp["A"][s]["real"]] * 2, [-0.5, 1.5], color=plots.TEXT, lw=1.6)
        ax.set_yticks([1, 0], ["A", "B"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(LABELS[s], loc="left", fontsize=10)
    axes[0].text(1, 1.02, "black line: real 2015–2020", transform=axes[0].transAxes, ha="right",
                 fontsize=9, color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, out_dir, "month_stats")
    return res


REPORTS = {"months": report_months}


def _split(cases: list[dict], kind: str) -> list[dict]:
    return [c for c in cases if c["kind"] == kind]


def _hedge_stats(b: dict, hedger) -> dict:
    """Spread of hedged P&L (% of F0) for a network or the delta, and mean |net - delta|."""
    import torch

    from dh import net

    with torch.no_grad():
        p, _ = net.pnl(b, hedger)
        pct = 100 * p / b["F"][:, 0]
        out = {"sd": float(pct.std()), "mean": float(pct.mean()), "_pct": pct.double().numpy()}
        if not isinstance(hedger, torch.nn.Module):
            return out
        diffs, held = [], torch.zeros_like(b["F"][:, 0])
        for k in range(b["F"].shape[1] - 1):
            live = b["t"][:, k] < b["T"]
            d_net = hedger(net.features(b, k, held))
            diffs.append((d_net - net.bs_delta(b, k, held)).abs()[live])
            held = d_net
        out["gap"] = float(torch.cat(diffs).mean())
    return out


def _ratio_band(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 3) -> tuple:
    """5-95% range of sd(a)/sd(b) over months resampled together (paired)."""
    rng = np.random.default_rng(seed)
    i = rng.integers(len(a), size=(n, len(a)))
    r = a[i].std(axis=1, ddof=1) / b[i].std(axis=1, ddof=1)
    return float(np.percentile(r, 5)), float(np.percentile(r, 95))


def report_nocost(out_dir: Path) -> dict:
    """Deep hedging without costs. One network per option type, trained to minimise the variance
    of hedged P&L on 50,000 months, scored on 10,000 held-out months: (1) Black-Scholes months,
    each option moving at its own sold vol, where the answer is the Black-76 delta; (2) source A
    months; then (3) the real 2015-2020 months. Needs DH_LAKE_DIR and DH_IV_DIR."""
    import torch

    from dh import net, sources

    torch.set_num_threads(4)
    close = sources.nifty_history()
    p = sources.fit_garch(sources.log_returns(close))
    cases = data.month_cases()
    nifty = data.nifty_close()
    nifty = nifty[nifty.index < data.TEST_START]
    h20 = {c["date"]: sources.hist20(nifty, c["date"]) for c in cases}
    s0 = np.array([h20[c["date"]] for c in cases])
    n_train, n_test = 50_000, 10_000
    worlds = {"Black-Scholes": sources.gbm(cases, n_train + n_test, seed=11),
              "A": sources.simulate_garch(p, cases, s0, n_train + n_test, seed=12)}
    res, weights, stats = {}, {}, {}
    for w, months in worlds.items():
        for kind in ("call", "put"):
            ms = _split(months, kind)
            hs = np.array([h20[c["date"]] for c in ms])
            train = net.batch(ms[:n_train], hs[:n_train])
            test = net.batch(ms[n_train:], hs[n_train:])
            model = net.train(train, kind)
            weights[f"{w}|{kind}"] = net.export(model)
            sn, sd = _hedge_stats(test, model), _hedge_stats(test, net.bs_delta)
            real = _split(cases, kind)
            br = net.batch(real, np.array([h20[c["date"]] for c in real]))
            rn, rd = _hedge_stats(br, model), _hedge_stats(br, net.bs_delta)
            lo, hi = _ratio_band(rn.pop("_pct"), rd.pop("_pct"))
            sn.pop("_pct"), sd.pop("_pct")
            stats[f"{w}|{kind}"] = {"held_out": {"net": sn, "delta": sd},
                                    "real": {"net": rn, "delta": rd, "ratio_lo": lo,
                                             "ratio_hi": hi}}
            res[f"trained on {w}, {kind}"] = (
                f"held-out spread {sn['sd']:.3f}% vs delta {sd['sd']:.3f}% (mean |net - delta| "
                f"{sn['gap']:.3f}); real 2015-2020 ({len(real)}) spread {rn['sd']:.3f}% vs delta "
                f"{rd['sd']:.3f}% (gap {rn['gap']:.3f}); real spread ratio net/delta "
                f"{rn['sd'] / rd['sd']:.2f}, 90% range over resampled months {lo:.2f} to {hi:.2f}")
    _write("nocost", {"weights": weights, "stats": stats})
    far = torch.tensor([[12 * 20 / 365, -0.08, 0.13, 0.13, 0.0]])
    for w in worlds:
        for kind in ("call", "put"):
            m = net.Hedger(kind)
            _load_weights(m, weights[f"{w}|{kind}"])
            with torch.no_grad():
                res[f"8% below the strike, 20 days left, vol 13%: trained on {w}, {kind}"] = (
                    f"network {m(far).item():+.2f}, delta "
                    f"{float(bs.delta(np.exp(-0.08), 1.0, 20 / 365, data.R, 0.13, kind)):+.2f}")

    # chart: learned hedge against the delta across moneyness, 20 and 5 days left
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    mk = np.linspace(-0.08, 0.08, 81)
    for ax, kind in zip(axes, ("call", "put"), strict=True):
        for days_left, ls in ((20, "-"), (5, "--")):
            T = days_left / 365
            x = torch.tensor(np.c_[np.full_like(mk, 12 * T), mk, np.full_like(mk, 0.13),
                                   np.full_like(mk, 0.13), np.zeros_like(mk)], dtype=torch.float32)
            delta = bs.delta(np.exp(mk), 1.0, T, data.R, 0.13, kind)
            ax.plot(100 * mk, delta, color=plots.MUTED, lw=2.4, ls=ls)
            for w, col in (("Black-Scholes", plots.SERIES[0]), ("A", plots.SERIES[1])):
                m = net.Hedger(kind)
                _load_weights(m, weights[f"{w}|{kind}"])
                with torch.no_grad():
                    ax.plot(100 * mk, m(x).numpy(), color=col, lw=1.6, ls=ls)
        ax.set_title(f"{'At-the-money call' if kind == 'call' else '95% put'}", loc="left")
        ax.set_xlabel("NIFTY futures above the strike (%)")
    axes[0].set_ylabel("Futures held per option")
    fig.suptitle("Grey: Black-76 delta · blue: trained on Black-Scholes months · orange: trained "
                 "on source A · solid 20 days left, dashed 5 (vol 13%)", x=0.01, ha="left",
                 fontsize=9)
    plots.save(fig, out_dir, "nocost")
    return res


def _load_weights(model, w: dict) -> None:
    import torch

    model.scale = tuple(w["scale"])
    layers = [m for m in model.body if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m, lw in zip(layers, w["layers"], strict=True):
            m.weight.copy_(torch.tensor(lw["W"]))
            m.bias.copy_(torch.tensor(lw["b"]))


REPORTS["nocost"] = report_nocost


LAMS = (0.5, 1.0, 2.0, 4.0, 8.0)


def _holds(b: dict, hedger) -> list:
    """Futures held after each close, per month (rounded), for the lab."""
    import torch

    from dh import net

    out = []
    with torch.no_grad():
        held = torch.zeros_like(b["F"][:, 0])
        for k in range(b["F"].shape[1] - 1):
            live = b["t"][:, k] < b["T"]
            new = hedger(net.features(b, k, held)) if isinstance(hedger, torch.nn.Module) \
                else hedger(b, k, held)
            held = torch.where(live, new, held)
            out.append(torch.where(live, held, torch.full_like(held, float("nan"))))
    a = torch.stack(out, dim=1).double().numpy()
    return np.where(np.isnan(a), None, np.round(a, 3)).tolist()
BAND_HS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1)


def _score(b: dict, hedger) -> dict:
    """Result after futures costs (% of F0): mean, spread, expected shortfall 95% (mean of the worst
    5%), mean cost, trades per month; and the per-month results."""
    import torch

    from dh import net

    with torch.no_grad():
        tr = []
        p, paid = net.pnl(b, hedger, net.trade_cost_t, tr)
        x = (100 * p / b["F"][:, 0]).double().numpy()
        c = (100 * paid / b["F"][:, 0]).double().numpy()
    worst = np.sort(x)[: max(1, int(0.05 * len(x)))]
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "es95": float(-worst.mean()),
            "cost": float(c.mean()), "trades": float(tr[0].double().mean()), "_x": x}


def report_costs(out_dir: Path) -> dict:
    """With Indian futures costs (2026 rates). Networks trained on 50,000 source-A months per option
    with a mean-variance loss (lambda 0.5 to 8) against daily delta hedging and delta bands
    (0.01 to 0.1), scored on 10,000 held-out A months; then, reported only, on the 71 real
    2015-2020 months, with the band book (0.03 call, 0.01 put) against the lambda-1 network
    book, paired by month. Needs DH_LAKE_DIR and DH_IV_DIR."""
    import torch

    from dh import costs, net, sources

    torch.set_num_threads(4)
    close = sources.nifty_history()
    p = sources.fit_garch(sources.log_returns(close))
    cases = data.month_cases()
    nifty = data.nifty_close()
    nifty = nifty[nifty.index < data.TEST_START]
    h20 = {c["date"]: sources.hist20(nifty, c["date"]) for c in cases}
    s0 = np.array([h20[c["date"]] for c in cases])
    n_train, n_test = 50_000, 10_000
    months = sources.simulate_garch(p, cases, s0, n_train + n_test, seed=12)
    res, frontier, weights, real_x, paths = {}, {}, {}, {}, {}
    for kind in ("call", "put"):
        ms = _split(months, kind)
        hs = np.array([h20[c["date"]] for c in ms])
        train = net.batch(ms[:n_train], hs[:n_train])
        test = net.batch(ms[n_train:], hs[n_train:])
        real = _split(cases, kind)
        br = net.batch(real, np.array([h20[c["date"]] for c in real]))
        rows = []
        for h in BAND_HS:
            s, r = _score(test, net.band(h)), _score(br, net.band(h))
            real_x[f"band {h}|{kind}"] = r.pop("_x")
            s.pop("_x")
            name = "delta daily" if h == 0 else f"band {h}"
            rows.append({"hedge": name, "held_out": s, "real": r})
        for lam in LAMS:
            model = net.train(train, kind, loss=net.mean_variance(lam), cost=net.trade_cost_t)
            weights[f"{lam}|{kind}"] = net.export(model)
            s, r = _score(test, model), _score(br, model)
            real_x[f"net {lam}|{kind}"] = r.pop("_x")
            s.pop("_x")
            rows.append({"hedge": f"network λ {lam}", "held_out": s, "real": r})
            if lam == 1.0:
                paths[kind] = {"net": _holds(br, model), "delta": _holds(br, net.band(0.0)),
                               "band": _holds(br, net.band(costs.BANDS[kind]))}
        # the no-cost network (variance loss, hedge held off) on the same months, scored with costs
        model = net.train(train, kind)
        s, r = _score(test, model), _score(br, model)
        s.pop("_x"), r.pop("_x")
        rows.append({"hedge": "network trained without costs", "held_out": s, "real": r})
        frontier[kind] = rows
        for row in rows:
            s, r = row["held_out"], row["real"]
            res[f"{kind}, {row['hedge']}"] = (
                f"held-out A: mean {s['mean']:+.3f}%, spread {s['sd']:.3f}, worst-5% avg "
                f"{-s['es95']:+.3f}, cost {s['cost']:.3f}, trades {s['trades']:.1f}; "
                f"real 2015-2020: mean {r['mean']:+.3f}, spread {r['sd']:.3f}, "
                f"cost {r['cost']:.3f}, trades {r['trades']:.1f}")

    # real months, the band book against the lambda-1 network book, paired by month
    opt = []
    for c in cases:
        prem = float(bs.black76(c["F"][0], c["K"], c["T"], data.R, c["vol"], c["kind"]))
        opt.append(100 * costs.option_cost(-1.0, prem) * np.exp(data.R * c["T"]) / c["F"][0])
    opt = np.array(opt)
    band_book = real_x[f"band {costs.BANDS['call']}|call"] - opt[0::2] + \
        real_x[f"band {costs.BANDS['put']}|put"] - opt[1::2]
    net_book = real_x["net 1.0|call"] - opt[0::2] + real_x["net 1.0|put"] - opt[1::2]
    d = net_book - band_book
    rng = np.random.default_rng(4)
    means = d[rng.integers(len(d), size=(5000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [5, 95])
    res["real 2015-2020 book (call + put, after futures and option costs), % of NIFTY a month"] = (
        f"band book mean {band_book.mean():+.3f} (spread {band_book.std(ddof=1):.3f}); network "
        f"(λ 1) {net_book.mean():+.3f} ({net_book.std(ddof=1):.3f}); network minus band "
        f"{d.mean():+.3f}, 90% range over resampled months {lo:+.3f} to {hi:+.3f}")
    fut = {k: next(r["real"]["cost"] for r in frontier[k] if r["hedge"] == f"band {costs.BANDS[k]}")
           for k in ("call", "put")}
    res["real 2015-2020 band book futures cost, % of NIFTY a month"] = (
        f"call {fut['call']:.3f} + put {fut['put']:.3f} = {fut['call'] + fut['put']:.3f}")
    _write("costs", {"frontier": frontier, "weights": weights, "paths": paths,
                     "dates": [f"{c['date']:%Y-%m}" for c in cases[::2]],
                     "book": {"band": band_book.tolist(), "net": net_book.tolist(),
                              "diff_lo": float(lo), "diff_hi": float(hi)}})

    # chart: mean against spread on held-out A months, bands vs networks
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, kind in zip(axes, ("call", "put"), strict=True):
        rows = frontier[kind]
        for pick, col, lab in ((lambda r: not r["hedge"].startswith("network"), plots.MUTED,
                                "delta band (0 to 0.1)"),
                               (lambda r: r["hedge"].startswith("network λ"), plots.SERIES[0],
                                "network (λ 0.5 to 8)")):
            sel = [r for r in rows if pick(r)]
            ax.plot([r["held_out"]["sd"] for r in sel], [r["held_out"]["mean"] for r in sel],
                    "o-", color=col, lw=1.6, ms=7, label=lab)
        ax.set_title("At-the-money call" if kind == "call" else "95% put", loc="left")
        ax.set_xlabel("Spread of the result (% of NIFTY)")
    axes[0].set_ylabel("Average result after costs (% of NIFTY)")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Held-out source-A months: up and to the left is better", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    plots.save(fig, out_dir, "costs")
    return res


REPORTS["costs"] = report_costs


RISKS = (("mean–variance λ 1", "mean_variance", 1.0), ("mean–variance λ 4", "mean_variance", 4.0),
         ("expected shortfall 95%", "expected_shortfall", 0.95), ("entropic γ 1", "entropic", 1.0),
         ("entropic γ 4", "entropic", 4.0))


def report_risk(out_dir: Path) -> dict:
    """What risk the hedge fights. With 2026 futures costs, one network per option and risk measure
    (mean-variance lambda 1 and 4, expected shortfall 95%, entropic gamma 1 and 4), trained on the
    finding 3 source-A months and scored on the same 10,000 held-out months: every measure for every
    network, the tail, the hedge's distance from the delta, and the indifference price: every
    measure here is cash-invariant, so adding rho(x) to every month's result (at expiry, % of F0)
    makes the sale just worth it; reported beside the average premium received. Then,
    reported only, the 71 real 2015-2020 months. Needs DH_LAKE_DIR and DH_IV_DIR."""
    import torch

    from dh import net, sources

    torch.set_num_threads(4)
    close = sources.nifty_history()
    p = sources.fit_garch(sources.log_returns(close))
    cases = data.month_cases()
    nifty = data.nifty_close()
    nifty = nifty[nifty.index < data.TEST_START]
    h20 = {c["date"]: sources.hist20(nifty, c["date"]) for c in cases}
    s0 = np.array([h20[c["date"]] for c in cases])
    n_train, n_test = 50_000, 10_000
    months = sources.simulate_garch(p, cases, s0, n_train + n_test, seed=12)
    losses = {name: getattr(net, f)(a) for name, f, a in RISKS}
    qs = np.arange(0.5, 100, 0.5)
    res, out, weights = {}, {}, {}
    for kind in ("call", "put"):
        ms = _split(months, kind)
        hs = np.array([h20[c["date"]] for c in ms])
        train = net.batch(ms[:n_train], hs[:n_train])
        test = net.batch(ms[n_train:], hs[n_train:])
        real = _split(cases, kind)
        br = net.batch(real, np.array([h20[c["date"]] for c in real]))
        rows = []
        for name, _, _ in RISKS:
            model = net.train(train, kind, loss=losses[name], cost=net.trade_cost_t)
            weights[f"{name}|{kind}"] = net.export(model)
            with torch.no_grad():
                pt, paid = net.pnl(test, model, net.trade_cost_t)
                pr, _ = net.pnl(br, model, net.trade_cost_t)
                q = test["prem"] * torch.exp(test["r"] * test["T"])
                x = (100 * pt / test["F"][:, 0]).double().numpy()
                xr = (100 * pr / br["F"][:, 0]).double().numpy()
                row = {"risk": name,
                       "cross": {m: float(f(pt, test)) for m, f in losses.items()},
                       "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                       "es95": float(losses["expected shortfall 95%"](pt, test)),
                       "es99": float(net.expected_shortfall(0.99)(pt, test)),
                       "worst": float(x.min()),
                       "cost": float((100 * paid / test["F"][:, 0]).mean()),
                       "gap": _hedge_stats(test, model)["gap"],
                       "extra": float(losses[name](pt, test)),
                       "prem": float((100 * q / test["F"][:, 0]).mean()),
                       "quantiles": np.round(np.percentile(x, qs), 4).tolist(),
                       "real": {"mean": float(xr.mean()), "sd": float(xr.std(ddof=1)),
                                "es95": float(losses["expected shortfall 95%"](pr, br)),
                                "worst": float(xr.min())}}
            rows.append(row)
            r = row["real"]
            res[f"{kind}, {name}"] = (
                f"held-out A: mean {row['mean']:+.3f}%, spread {row['sd']:.3f}, "
                f"ES95 {row['es95']:.3f}, ES99 {row['es99']:.3f}, worst {row['worst']:+.3f}, "
                f"cost {row['cost']:.3f}, "
                f"|net - delta| {row['gap']:.3f}, extra premium to be worth selling "
                f"{row['extra']:+.3f} on {row['prem']:.3f} received "
                f"({(row['prem'] + row['extra']) / row['prem']:.2f}x); "
                f"real 2015-2020: mean {r['mean']:+.3f}, spread {r['sd']:.3f}, "
                f"ES95 {r['es95']:.3f}, worst {r['worst']:+.3f}")
        for m in losses:
            vals = {row["risk"]: row["cross"][m] for row in rows}
            best = min(vals, key=vals.get)
            res[f"{kind}, held-out value of {m} (lower is better)"] = (
                ", ".join(f"{k} {v:+.4f}" for k, v in vals.items()) + f"; lowest: {best}")
        out[kind] = rows
    _write("risk", {"rows": out, "q": qs.tolist(), "weights": weights})

    # chart: the worst 10% of held-out months, by risk measure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    tail = qs <= 10
    for ax, kind in zip(axes, ("call", "put"), strict=True):
        for i, row in enumerate(out[kind]):
            ax.plot(qs[tail], np.array(row["quantiles"])[tail], color=plots.SERIES[i], lw=1.8,
                    label=row["risk"])
        ax.set_title("At-the-money call" if kind == "call" else "95% put", loc="left")
        ax.set_xlabel("Share of months doing this badly or worse (%)")
    axes[0].set_ylabel("Result after costs (% of NIFTY)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Held-out source-A months: the worst 10%, by the risk the network was trained on",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    plots.save(fig, out_dir, "risk")
    return res


REPORTS["risk"] = report_risk


def report_choose(out_dir: Path) -> dict:
    """Which training source and risk setting, chosen on the 71 real 2015-2020 months by the rule in
    runs/choice-rule.md: sources A (fitted GARCH) and B (5-day block bootstrap), the five risk
    settings of finding 4, each scored as the book (call + put after futures and option
    costs).
    The delta-band book is reported beside. Needs DH_LAKE_DIR and DH_IV_DIR."""
    import torch

    from dh import costs, months, net, sources

    torch.set_num_threads(4)
    close = sources.nifty_history()
    r = sources.log_returns(close)
    p = sources.fit_garch(r)
    cases = data.month_cases()
    nifty = data.nifty_close()
    nifty = nifty[nifty.index < data.TEST_START]
    h20 = {c["date"]: sources.hist20(nifty, c["date"]) for c in cases}
    s0 = np.array([h20[c["date"]] for c in cases])
    n_train, n_all = 50_000, 60_000
    src = {"A": sources.simulate_garch(p, cases, s0, n_all, seed=12),
           "B": sources.bootstrap(r, cases, n_all, seed=13)}
    real = {k: _split(cases, k) for k in ("call", "put")}
    br = {k: net.batch(v, np.array([h20[c["date"]] for c in v])) for k, v in real.items()}
    opt = {k: np.array([100 * costs.option_cost(-1.0, float(bs.black76(
        c["F"][0], c["K"], c["T"], data.R, c["vol"], k))) * np.exp(data.R * c["T"]) / c["F"][0]
        for c in v]) for k, v in real.items()}

    def book(hedge: dict) -> np.ndarray:
        x = []
        for k in ("call", "put"):
            with torch.no_grad():
                pk, _ = net.pnl(br[k], hedge[k], net.trade_cost_t)
            x.append((100 * pk / br[k]["F"][:, 0]).double().numpy() - opt[k])
        return x[0] + x[1]

    def stats(x: np.ndarray) -> dict:
        return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                "t": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
                "worst": float(x.min()), "fall": months.worst_fall(x)}

    band = book({k: net.band(costs.BANDS[k]) for k in ("call", "put")})
    rows, weights = [], {}
    for s, ms in src.items():
        train = {}
        for k in ("call", "put"):
            v = _split(ms, k)[:n_train]
            train[k] = net.batch(v, np.array([h20[c["date"]] for c in v]))
        for name, f, a in RISKS:
            nets = {k: net.train(train[k], k, loss=getattr(net, f)(a), cost=net.trade_cost_t)
                    for k in ("call", "put")}
            x = book(nets)
            rows.append({"name": f"{s}, {name}", **stats(x), "book": x.tolist()})
            weights[f"{s}, {name}"] = {k: net.export(m) for k, m in nets.items()}
    pick = months.choose(rows)
    res = {}
    for row in rows:
        ok = row["mean"] > 0 and row["fall"] <= 24 * row["mean"]
        res[f"real 2015-2020 book, {row['name']}"] = (
            f"mean {row['mean']:+.3f}% a month, spread {row['sd']:.3f}, t {row['t']:.2f}, "
            f"worst month {row['worst']:+.3f}, worst fall {row['fall']:.3f} "
            f"(limit {24 * row['mean']:.3f}): "
            f"{'qualifies' if ok else 'out'}")
    b = stats(band)
    res["real 2015-2020 band book (reported beside)"] = (
        f"mean {b['mean']:+.3f}, spread {b['sd']:.3f}, t {b['t']:.2f}, "
        f"worst month {b['worst']:+.3f}, worst fall {b['fall']:.3f}")
    d = np.array(pick["book"]) - band
    rng = np.random.default_rng(5)
    lo, hi = np.percentile(d[rng.integers(len(d), size=(5000, len(d)))].mean(axis=1), [5, 95])
    res["chosen"] = (f"{pick['name']}; chosen minus band {d.mean():+.3f}% a month, 90% range over "
                     f"resampled months {lo:+.3f} to {hi:+.3f}")
    _write("choose", {"rows": rows, "band": band.tolist(),
                      "band_stats": b, "chosen": pick["name"], "weights": weights[pick["name"]],
                      "dates": [f"{c['date']:%Y-%m}" for c in real["call"]],
                      "diff_lo": float(lo), "diff_hi": float(hi)})

    _plot_choose(json.loads((DOCS / "choose.json").read_text(encoding="utf-8")), out_dir)
    return res


REPORTS["choose"] = report_choose


def report_check(out_dir: Path) -> dict:
    """The once-only check on 2021-2026 (rule in runs/check.json, pushed before the run): the
    networks chosen in finding 5 against the delta band, the call + put book per month after futures
    and option costs at 2026 rates, paired by month. The same with each trade's own date's STT is
    reported beside. Refuses to run unless runs/check.json is pending with the pinned networks.
    Needs DH_LAKE_DIR and DH_IV_DIR."""
    import pandas as pd
    import torch

    from dh import check, costs, months, net, sources

    torch.set_num_threads(4)
    chosen = json.loads((DOCS / "choose.json").read_text(encoding="utf-8"))
    rule = check.claim(check.CHECK, chosen["weights"])
    cases = data.test_cases(rule)
    nifty = data.nifty_close()
    nets = {k: check.load_net(k, chosen["weights"][k]) for k in ("call", "put")}
    books = {}
    for dated in (False, True):
        x = {"net": 0.0, "band": 0.0}
        for k in ("call", "put"):
            cs = _split(cases, k)
            b = net.batch(cs, np.array([sources.hist20(nifty, c["date"]) for c in cs]))
            if dated:
                sell = np.full(tuple(b["F"].shape), costs.RATE_SELL)
                for i, c in enumerate(cs):
                    days = c["date"] + pd.to_timedelta(np.round(c["t"] * 365), unit="D")
                    sell[i, : len(days)] = [costs.RATE_SELL - costs.STT + costs.fut_stt(d)
                                            for d in days]
                cost = net.dated_cost(torch.as_tensor(sell, dtype=b["F"].dtype))
            else:
                cost = net.trade_cost_t
            opt = np.array([100 * costs.option_cost(
                -1.0, float(bs.black76(c["F"][0], c["K"], c["T"], data.R, c["vol"], k)),
                costs.opt_stt(c["date"]) if dated else costs.OPT_STT)
                * np.exp(data.R * c["T"]) / c["F"][0] for c in cs])
            for name, hedge in (("net", nets[k]), ("band", net.band(costs.BANDS[k]))):
                with torch.no_grad():
                    p, _ = net.pnl(b, hedge, cost)
                x[name] = x[name] + (100 * p / b["F"][:, 0]).double().numpy() - opt
        books["dated" if dated else "2026"] = x

    def verdict(x: dict) -> dict:
        n, d = x["net"], x["net"] - x["band"]
        out = {"months": len(n), "net_mean": float(n.mean()), "band_mean": float(x["band"].mean()),
               "diff_mean": float(d.mean()), "p": check.block_p(d),
               "t": float(n.mean() / n.std(ddof=1) * np.sqrt(len(n))),
               "fall": months.worst_fall(n), "band_fall": months.worst_fall(x["band"]),
               "limit": float(24 * n.mean())}
        out["pass"] = {"1 difference > 0, p < 0.05": out["diff_mean"] > 0 and out["p"] < 0.05,
                       "2 t >= 2": out["t"] >= 2,
                       "3 fall <= 2 years of profit": out["fall"] <= out["limit"]}
        out["reopens"] = all(out["pass"].values())
        return out

    res, results = {}, {}
    for key, x in books.items():
        v = verdict(x)
        results[key] = v
        tag = "2026 rates (the check)" if key == "2026" else "each trade's own date's STT (beside)"
        res[tag] = (
            f"{v['months']} months; network book {v['net_mean']:+.3f}% a month (t {v['t']:.2f}, "
            f"worst fall {v['fall']:.3f}, limit {v['limit']:.3f}); "
            f"band book {v['band_mean']:+.3f}% (worst fall {v['band_fall']:.3f}); "
            f"network minus band {v['diff_mean']:+.3f}, one-sided block p {v['p']:.3f}; conditions "
            + ", ".join(f"{k}: {'yes' if ok else 'no'}" for k, ok in v["pass"].items())
            + f"; the learned hedge passes: {'yes' if v['reopens'] else 'no'}")
    dates = [f"{c['date']:%Y-%m}" for c in _split(cases, "call")]
    res["months"] = f"{dates[0]} to {dates[-1]}"
    rule.update({"status": "done", "results": results, "tested_months": [dates[0], dates[-1]]})
    check._save(check.CHECK, rule)
    _write("check", {"dates": dates, "results": results,
                     "books": {k: {n: v.tolist() for n, v in x.items()} for k, x in books.items()}})

    _plot_check(json.loads((DOCS / "check.json").read_text(encoding="utf-8")), out_dir)
    return res


REPORTS["check"] = report_check


def report_verdict(out_dir: Path) -> dict:
    """Does a learned hedge make selling and hedging NIFTY options worth it? Reads the committed
    results only (docs/data/choose.json, check.json): the chosen network's book minus the delta
    band's, per month, on 2015-2020 (where it was chosen) and 2021-2026 (the once-only check), both
    at 2026 rates. Needs no market data."""
    chosen = json.loads((DOCS / "choose.json").read_text(encoding="utf-8"))
    chk = json.loads((DOCS / "check.json").read_text(encoding="utf-8"))
    pick = next(r for r in chosen["rows"] if r["name"] == chosen["chosen"])
    parts = {"2015-2020 (chosen on)": (np.array(pick["book"]), np.array(chosen["band"])),
             "2021-2026 (once-only check)": (np.array(chk["books"]["2026"]["net"]),
                                             np.array(chk["books"]["2026"]["band"]))}
    res, diffs = {}, []
    for name, (n, b) in parts.items():
        d = n - b
        diffs.append(d)
        res[f"network minus band, {name}"] = (
            f"{len(d)} months: {d.mean():+.3f}% of NIFTY a month, network ahead in "
            f"{(d > 0).mean():.0%} of months; network book {n.mean():+.3f}, "
            f"band book {b.mean():+.3f}")
    d = np.concatenate(diffs)
    res["network minus band, all months"] = (f"{len(d)} months: {d.mean():+.3f}% a month, running "
                                            f"total {d.sum():+.2f}% of NIFTY")
    dates = chosen["dates"] + chk["dates"]
    cut = [dates.index("2020-02"), dates.index("2021-01"), len(d)]
    res["network minus band, running total by stretch"] = (
        f"2015-01 to 2020-01 {d[:cut[0]].sum():+.2f}% ({d[:cut[0]].mean():+.3f} a month), "
        f"2020-02 to 2020-11 {d[cut[0]:cut[1]].sum():+.2f}%, "
        f"2021-01 to {dates[-1]} {d[cut[1]:].sum():+.2f}% ({d[cut[1]:].mean():+.3f} a month)")
    lo, hi = int(d.argmin()), int(d.argmax())
    res["network minus band, extreme months"] = (
        f"worst {dates[lo]} {d[lo]:+.3f}%, best {dates[hi]} {d[hi]:+.3f}%; without the worst month "
        f"the average is {np.delete(d, lo).mean():+.3f}% a month")
    _write("verdict", {"dates": chosen["dates"] + chk["dates"], "diff": np.round(d, 5).tolist(),
                       "split": len(diffs[0])})

    fig, ax = plt.subplots(figsize=(11, 4.6))
    t = np.arange(1, len(d) + 1)
    run = np.cumsum(d)
    ax.plot(t[: len(diffs[0])], run[: len(diffs[0])], color=plots.MUTED, lw=2,
            label="2015–2020: candidates scored and the network chosen")
    ax.plot(t[len(diffs[0]) - 1:], run[len(diffs[0]) - 1:], color=plots.SERIES[0], lw=2.2,
            label="2021–2026: once-only check")
    ax.axhline(0, color=plots.GRID, lw=1)
    ax.set_xlabel("Months since 2015-01")
    ax.set_ylabel("Running total, % of NIFTY")
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Network book minus delta-band book, call + put after all costs (2026 rates)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    plots.save(fig, out_dir, "verdict")
    return res


REPORTS["verdict"] = report_verdict


def _plot_choose(d: dict, out_dir: Path) -> None:
    """Running sum of the 2015-2020 book: the chosen candidate and the band, the rest muted."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    t = np.arange(1, len(d["band"]) + 1)
    for row in d["rows"]:
        if row["name"] != d["chosen"]:
            ax.plot(t, np.cumsum(row["book"]), color=plots.MUTED, lw=1, alpha=0.6)
    pick = next(r for r in d["rows"] if r["name"] == d["chosen"])
    ax.plot(t, np.cumsum(d["band"]), color=plots.SERIES[1], lw=2, label="Delta band (0.03 / 0.01)")
    ax.plot(t, np.cumsum(pick["book"]), color=plots.SERIES[0], lw=2.2,
            label=f"Chosen: {pick['name']}")
    ax.set_xlabel(f"Months since {d['dates'][0]}")
    ax.set_ylabel("Running sum, % of NIFTY")
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Real 2015–2020 months, call + put after all costs (grey: the other 9 candidates)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    plots.save(fig, out_dir, "choose")


def _plot_check(d: dict, out_dir: Path) -> None:
    """Running totals on the 2021-2026 check months, 2026 rates."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = d["books"]["2026"]
    t = np.arange(1, len(d["dates"]) + 1)
    ax.plot(t, np.cumsum(x["band"]), color=plots.SERIES[1], lw=2, label="Delta band (0.03 / 0.01)")
    ax.plot(t, np.cumsum(x["net"]), color=plots.SERIES[0], lw=2.2,
            label="Network (A, mean–variance λ 1)")
    ax.axhline(0, color=plots.GRID, lw=1)
    ax.set_xlabel(f"Months since {d['dates'][0]}")
    ax.set_ylabel("Running sum, % of NIFTY")
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Once-only check, real 2021–2026 months, call + put after all costs (2026 rates)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    plots.save(fig, out_dir, "check")


def report_charts(out_dir: Path) -> dict:
    """Redraw the choice and check charts from the committed results (no market data, no training;
    the check itself never re-runs)."""
    for name, plot in (("choose", _plot_choose), ("check", _plot_check)):
        plot(json.loads((DOCS / f"{name}.json").read_text(encoding="utf-8")), out_dir)
    return {"redrawn": "choose, check"}


REPORTS["charts"] = report_charts
