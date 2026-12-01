"""`dh report <topic>`: each topic's numbers and charts, built from committed code only. Results
the lab needs are written to docs/data/<topic>.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dh import plots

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
    from dh import data, months, sources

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
