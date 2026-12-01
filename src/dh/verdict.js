(() => {
  const D = JSON.parse(document.getElementById("dh-verdict").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const run = D.diff.reduce((a, v) => (a.push((a.length ? a[a.length - 1] : 0) + v), a), []);
  const s = D.split;
  function draw() {
    const line = (lo, hi, name, color) => ({ x: D.dates.slice(lo, hi), y: run.slice(lo, hi), mode: "lines",
      name, line: { color, width: 2.2 }, hovertemplate: "%{x}: %{y:.2f}%<extra>" + name + "</extra>" });
    Plotly.react("c-verdict", [
      line(0, s, "2015–2020 (chosen on)", css("--muted")),
      line(s - 1, run.length, "2021–2026 (once-only check)", css("--accent")),
    ], {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 100 : 60 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "x unified",
      xaxis: { title: "Month sold", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Network minus band (%)", gridcolor: css("--grid"), zeroline: true, zerolinecolor: css("--grid") },
      legend: { orientation: "h", y: narrow() ? -0.4 : -0.28, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
