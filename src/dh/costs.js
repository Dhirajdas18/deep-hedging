(() => {
  const D = JSON.parse(document.getElementById("dh-costs").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const $ = (id) => document.getElementById(id);
  function draw() {
    const rows = D[$("co-kind").value], set = $("co-set").value;
    const trace = (pick, name, color) => {
      const sel = rows.filter(pick);
      return { x: sel.map((r) => r[set].sd), y: sel.map((r) => r[set].mean), mode: "lines+markers", name,
        line: { color, width: 2 }, marker: { color, size: 10 },
        customdata: sel.map((r) => [r.hedge, r[set].cost, r[set].trades]),
        hovertemplate: "%{customdata[0]}: average %{y:.3f}%, spread %{x:.3f}%<br>cost %{customdata[1]:.3f}%, %{customdata[2]:.1f} trades a month<extra></extra>" };
    };
    Plotly.react("c-costs", [
      trace((r) => !r.hedge.startsWith("network"), "Delta band (0 to 0.1)", css("--muted")),
      trace((r) => r.hedge.startsWith("network"), "Network (λ 0.5 to 8)", css("--accent")),
    ], {
      margin: { l: 64, r: 16, t: 8, b: narrow() ? 110 : 64 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "closest",
      xaxis: { title: "Spread of the result (% of NIFTY)", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Average after costs (%)", gridcolor: css("--grid"), zeroline: false },
      legend: { orientation: "h", y: narrow() ? -0.35 : -0.25, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  ["co-kind", "co-set"].forEach((id) => $(id).addEventListener("input", draw));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
