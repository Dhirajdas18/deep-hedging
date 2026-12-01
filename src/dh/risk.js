(() => {
  const D = JSON.parse(document.getElementById("dh-risk").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const $ = (id) => document.getElementById(id);
  const colors = ["--accent", "--accent-2", "--green", "--yellow", "--pink"];
  function draw() {
    const rows = D.rows[$("rk-kind").value], top = Number($("rk-zoom").value);
    const keep = D.q.map((q, i) => (q <= top ? i : -1)).filter((i) => i >= 0);
    Plotly.react("c-risk", rows.map((r, j) => ({
      x: keep.map((i) => D.q[i]), y: keep.map((i) => r.quantiles[i]), mode: "lines", name: r.risk,
      line: { color: css(colors[j]), width: 2 },
      hovertemplate: r.risk + ": %{x:.1f}% of months at %{y:.2f}% or worse<extra></extra>",
    })), {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 150 : 90 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "closest",
      xaxis: { title: "Share of months this bad or worse (%)", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Result after costs (%)", gridcolor: css("--grid"), zeroline: true, zerolinecolor: css("--grid") },
      legend: { orientation: "h", y: narrow() ? -0.3 : -0.22, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  ["rk-kind", "rk-zoom"].forEach((id) => $(id).addEventListener("input", draw));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
