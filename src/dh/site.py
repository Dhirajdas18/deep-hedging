"""The deep hedging lab: one static page built from code and the committed derived results
(docs/data), so the Pages build needs no raw data."""

import datetime
import json
import re
from pathlib import Path
from string import Template

from dh import plots

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
ICON = (
    "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E"
    "%3Cpath d=%22M1 10c2-6 4-6 6 0s4 6 6 0M1 8h14%22 fill=%22none%22"
    " stroke=%22%232a78d6%22 stroke-width=%221.6%22 stroke-linecap=%22round%22/%3E"
    "%3C/svg%3E"
)
HERE = Path(__file__).parent
MONTHS = Template((HERE / "months.html").read_text(encoding="utf-8"))
MONTHSJS = (HERE / "months.js").read_text(encoding="utf-8")
NOCOST = Template((HERE / "nocost.html").read_text(encoding="utf-8"))
NOCOSTJS = (HERE / "nocost.js").read_text(encoding="utf-8")
HEDGERJS = (HERE / "hedger.js").read_text(encoding="utf-8")
COSTS = Template((HERE / "costs.html").read_text(encoding="utf-8"))
COSTSJS = (HERE / "costs.js").read_text(encoding="utf-8")
RISK = Template((HERE / "risk.html").read_text(encoding="utf-8"))
RISKJS = (HERE / "risk.js").read_text(encoding="utf-8")
CHOOSE = Template((HERE / "choose.html").read_text(encoding="utf-8"))
CHOOSEJS = (HERE / "choose.js").read_text(encoding="utf-8")
CHECK = Template((HERE / "check.html").read_text(encoding="utf-8"))
CHECKJS = (HERE / "check.js").read_text(encoding="utf-8")
VERDICT = Template((HERE / "verdict.html").read_text(encoding="utf-8"))
VERDICTJS = (HERE / "verdict.js").read_text(encoding="utf-8")
DATA = Path("docs/data")
PAGE = Template((HERE / "page.html").read_text(encoding="utf-8"))
REPO = "https://github.com/Dhirajdas18/deep-hedging"


def _load(name: str) -> dict | None:
    f = DATA / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


LABELS = {"realised vol %": "Volatility, % a year",
          "worst day %": "Worst day, %",
          "band book % of F": "Call + put book, % of NIFTY",
          "days over 3% (pooled share %)": "Days over 3%, % of days",
          "excess kurtosis (pooled)": "Fat tails (kurtosis)"}


def months_section() -> str:
    d = _load("months")
    if d is None:
        return '<p class="note">The training months are being built.</p>'

    def cell(v):
        return f"{v['lo']:.2f} to {v['hi']:.2f} ({'inside' if v['match'] else 'outside'})"

    rows = "".join(
        f'<tr><th scope="row"><span class="text">{lab}</span></th>'
        f"<td>{d['stats']['A'][k]['real']:.2f}</td><td>{cell(d['stats']['A'][k])}</td>"
        f"<td>{cell(d['stats']['B'][k])}</td></tr>" for k, lab in LABELS.items())
    opts = "".join(f'<option value="{i}">{m}</option>' for i, m in enumerate(d["dates"]))
    return MONTHS.substitute(n=f"{d['n']:,}", monthopts=opts, rows=rows,
                             data=json.dumps({k: d[k] for k in ("dates", "real", "bands")}),
                             js=MONTHSJS)


def nocost_section() -> str:
    d = _load("nocost")
    if d is None:
        return '<p class="note">The no-cost network is being trained.</p>'
    st = d["stats"]
    name = {"Black-Scholes": "Black–Scholes months", "A": "source A"}
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{name[k.split("|")[0]]}, {k.split("|")[1]}</span>'
        f"</th><td>{v['held_out']['net']['sd']:.3f}</td><td>{v['held_out']['delta']['sd']:.3f}</td>"
        f"<td>{v['real']['net']['sd']:.3f}</td><td>{v['real']['delta']['sd']:.3f}</td></tr>"
        for k, v in st.items())
    gap = max(st[f"Black-Scholes|{k}"]["held_out"]["net"]["gap"] for k in ("call", "put"))
    headline = (f"Trained on Black–Scholes months, the network lands within {gap:.3f} futures of "
                "the textbook delta on average, as theory says it should.")
    return NOCOST.substitute(headline=headline, rows=rows, hedgerjs=HEDGERJS, js=NOCOSTJS,
                             data=json.dumps({"weights": d["weights"]}))


def costs_section() -> str:
    d = _load("costs")
    if d is None:
        return '<p class="note">The networks with costs are being trained.</p>'
    b = d["book"]
    band, net = sum(b["band"]) / len(b["band"]), sum(b["net"]) / len(b["net"])
    headline = (f"Real 2015–2020 months, call plus put after all costs: the delta-band book made "
                f"{band:+.3f}% of NIFTY a month, the network book (λ 1) {net:+.3f}% (difference "
                f"{net - band:+.3f}%, 90% range {b['diff_lo']:+.3f}% to {b['diff_hi']:+.3f}%).")
    opts = "".join(f'<option value="{i}">{m}</option>' for i, m in enumerate(d["dates"]))
    data = {k: d[k] for k in ("frontier", "paths")}
    return COSTS.substitute(headline=headline, monthopts=opts, data=json.dumps(data), js=COSTSJS)


def risk_section() -> str:
    d = _load("risk")
    if d is None:
        return '<p class="note">The networks for each risk are being trained.</p>'
    kname = {"call": "Call", "put": "Put"}
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{kname[k]}, {r["risk"]}</span></th>'
        f"<td>{r['mean']:+.3f}</td><td>{r['sd']:.3f}</td><td>{-r['es95']:+.3f}</td>"
        f"<td>{r['worst']:+.3f}</td><td>{(r['prem'] + r['extra']) / r['prem']:.2f}×</td>"
        f"<td>{r['real']['mean']:+.3f}</td><td>{r['real']['worst']:+.3f}</td></tr>"
        for k in ("call", "put") for r in d["rows"][k])
    ks = [(r["prem"] + r["extra"]) / r["prem"] for k in ("call", "put") for r in d["rows"][k]]
    headline = (f"Under every risk tried, selling and hedging is worth it on simulated months at a "
                f"premium between {min(ks):.2f}× and {max(ks):.2f}× the one actually received."
                if max(ks) < 1 else
                f"The premium at which selling and hedging is just worth it ranges from "
                f"{min(ks):.2f}× to {max(ks):.2f}× the one actually received, by risk and option.")
    data = {"rows": {k: [{"risk": r["risk"], "quantiles": r["quantiles"]} for r in v]
                     for k, v in d["rows"].items()}, "q": d["q"]}
    return RISK.substitute(headline=headline, rows=rows, data=json.dumps(data), js=RISKJS)


def choose_section() -> str:
    d = _load("choose")
    if d is None:
        return '<p class="note">The candidates are being trained.</p>'
    rows = "".join(
        f'<tr><th scope="row"><span class="text">{r["name"]}</span></th>'
        f"<td>{r['mean']:+.3f}</td><td>{r['sd']:.3f}</td><td>{r['worst']:+.3f}</td>"
        f"<td>{r['fall']:.3f}</td><td>{24 * r['mean']:+.3f}</td>"
        f"<td>{'yes' if r['mean'] > 0 and r['fall'] <= 24 * r['mean'] else 'no'}</td></tr>"
        for r in d["rows"])
    b = d["band_stats"]
    rows += (f'<tr><th scope="row"><span class="text">Delta band (beside)</span></th>'
             f"<td>{b['mean']:+.3f}</td><td>{b['sd']:.3f}</td><td>{b['worst']:+.3f}</td>"
             f"<td>{b['fall']:.3f}</td><td>{24 * b['mean']:+.3f}</td><td>—</td></tr>")
    pick = next(r for r in d["rows"] if r["name"] == d["chosen"])
    i = d["rows"].index(pick)
    opts = "".join(f'<option value="{j}"{" selected" if j == i else ""}>{r["name"]}</option>'
                   for j, r in enumerate(d["rows"]))
    none = not any(r["mean"] > 0 and r["fall"] <= 24 * r["mean"] for r in d["rows"])
    headline = (("No candidate qualified, so the rule took the smallest worst fall: " if none
                 else "The rule chose ") + f"{d['chosen']}: {pick['mean']:+.3f}% of NIFTY a month "
                f"against "
                f"{b['mean']:+.3f}% for the delta band (difference "
                f"{pick['mean'] - b['mean']:+.3f}%, "
                f"90% range {d['diff_lo']:+.3f}% to {d['diff_hi']:+.3f}%).")
    data = {"rows": [{"name": r["name"], "book": r["book"]} for r in d["rows"]],
            "band": d["band"], "dates": d["dates"]}
    return CHOOSE.substitute(headline=headline, opts=opts, rows=rows, data=json.dumps(data),
                             js=CHOOSEJS)


def check_section() -> str:
    d = _load("check")
    if d is None:
        return '<p class="note">The once-only check has not run yet.</p>'
    v = d["results"]["2026"]
    yes = lambda ok: "yes" if ok else "no"  # noqa: E731
    p = v["pass"]
    rows = (f'<tr><th scope="row"><span class="text">Network minus band, a month</span></th>'
            f"<td>above 0, p below 0.05</td><td>{v['diff_mean']:+.3f}%, p {v['p']:.3f}</td>"
            f"<td>{yes(p['1 difference > 0, p < 0.05'])}</td></tr>"
            f'<tr><th scope="row"><span class="text">Network book t</span></th>'
            f"<td>2 or more</td><td>{v['t']:.2f}</td><td>{yes(p['2 t >= 2'])}</td></tr>"
            f'<tr><th scope="row"><span class="text">Network book worst fall</span></th>'
            f"<td>at most {v['limit']:.3f}% (2 years of profit)</td><td>{v['fall']:.3f}%</td>"
            f"<td>{yes(p['3 fall <= 2 years of profit'])}</td></tr>")
    headline = (f"{v['months']} unseen months ({d['dates'][0]} to {d['dates'][-1]}): the network "
                f"book made {v['net_mean']:+.3f}% of NIFTY a month, the delta band "
                f"{v['band_mean']:+.3f}%. "
                + ("The learned hedge passes." if v["reopens"] else
                   "The learned hedge fails the check."))
    data = {"dates": d["dates"], "books": d["books"]}
    return CHECK.substitute(headline=headline, rows=rows, data=json.dumps(data), js=CHECKJS)


def verdict_section() -> str:
    d = _load("verdict")
    if d is None:
        return '<p class="note">The verdict comes after the once-only check.</p>'
    x, n = d["diff"], d["split"]
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    headline = (f"The network book trailed the delta band by {-mean(x[:n]):.3f}% of NIFTY a month "
                f"on 2015–2020 and {-mean(x[n:]):.3f}% on 2021–2026: a learned hedge did not make "
                "the sale pay more.")
    return VERDICT.substitute(headline=headline, data=json.dumps(d), js=VERDICTJS)


def method_section() -> str:
    return """<ul class="plain">
<li>The sold options are real: each month-end, NIFTY’s monthly at-the-money call and 95% put, 20–45
days to expiry, at their implied volatility. The hedge is NIFTY futures, set once a day at the
close.</li>
<li>Costs are India’s 2026 rates for futures and options, applied to every year; the once-only
check also shows each trade charged its own date’s securities transaction tax, beside the verdict.
Results are % of NIFTY’s value, not of the margin a broker would hold.</li>
<li>Research only, not investment advice.</li>
</ul>"""


SECTIONS = [
    (
        "The training months",
        "Made-up months the network trains on, beside the real months it will be judged on. "
        "Research only, not investment advice.",
        months_section,
    ),
    (
        "Deep hedging without costs",
        "A network learns how many futures to hold against a sold option, with no trading costs. "
        "Research only, not investment advice.",
        nocost_section,
    ),
    (
        "With Indian costs",
        "Every futures trade now pays India’s charges; the network weighs cost against risk. "
        "Research only, not investment advice.",
        costs_section,
    ),
    (
        "Which risk the hedge fights",
        "The same network trained against five different measures of risk: what changes in the bad "
        "months, and what premium makes selling worth it. Research only, not investment advice.",
        risk_section,
    ),
    (
        "Choosing the training source",
        "Ten candidate hedges (two training sources, five risks) scored on the real 2015–2020 "
        "months, and the one a rule fixed in advance chose. Research only, not investment advice.",
        choose_section,
    ),
    (
        "Once-only check, 2021–2026",
        "The chosen networks against the delta band on months nothing was trained or chosen on, "
        "run once by a rule pushed first. Research only, not investment advice.",
        check_section,
    ),
    (
        "Is a learned hedge worth it?",
        "The whole run, 2015–2026: the learned hedge against the delta band, month by month. "
        "Research only, not investment advice.",
        verdict_section,
    ),
    (
        "Method and caveats",
        "What the lab assumes, and what it leaves out.",
        method_section,
    ),
]


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_html() -> str:
    parts, nav = [], []
    for title, blurb, make in SECTIONS:
        sid = _slug(title)
        nav.append(f'<li><a href="#{sid}">{title}</a></li>')
        body = make()
        parts.append(f'<section id="{sid}">\n<h2>{title}</h2>\n<p>{blurb}</p>\n{body}\n</section>')
    dk = plots.DARK
    s = plots.SERIES
    return PAGE.substitute(
        updated=datetime.date.today().strftime("%d %b %Y").lstrip("0"),
        icon=ICON,
        font=FONT,
        repo=REPO,
        surface=plots.SURFACE,
        text=plots.TEXT,
        text2=plots.TEXT_2,
        grid=plots.GRID,
        accent=s[0],
        accent2=s[1],
        green=s[2],
        violet=s[6],
        yellow=s[3],
        pink=s[4],
        muted=plots.MUTED,
        d_surface=dk[plots.SURFACE],
        d_text=dk[plots.TEXT],
        d_text2=dk[plots.TEXT_2],
        d_grid=dk[plots.GRID],
        d_accent=dk[s[0]],
        d_accent2=dk[s[1]],
        d_green=dk[s[2]],
        d_violet=dk[s[6]],
        d_yellow=dk[s[3]],
        d_pink=dk[s[4]],
        d_muted="#6b6a64",
        nav="\n".join(nav),
        sections="\n".join(parts),
    )
