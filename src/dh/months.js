(() => {
  const D = JSON.parse(document.getElementById("dh-months").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const src = document.getElementById("mo-src");
  const month = document.getElementById("mo-month");
  const days = D.bands.A[0].map((_, i) => i);
  // all real months as one trace, broken by nulls, so the chart stays light
  const rx = [], ry = [];
  D.real.forEach((row) => { row.forEach((v, i) => { rx.push(i); ry.push(v); }); rx.push(null); ry.push(null); });
  function draw() {
    const b = D.bands[src.value];
    const band = (lo, hi, fill, name) => [
      { x: days, y: b[lo], mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x: days, y: b[hi], mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: fill, name,
        customdata: b[lo].map((v) => v), hovertemplate: "day %{x}: " + name + " %{customdata:.1f}% to %{y:.1f}%<extra></extra>" },
    ];
    const accent = css("--accent");
    const traces = [
      ...band(0, 4, accent + "33", "90% of months"),
      ...band(1, 3, accent + "66", "middle half"),
      { x: days, y: b[2], mode: "lines", name: "Middle", line: { color: accent, width: 2, dash: "dash" },
        hovertemplate: "day %{x}: middle %{y:.1f}%<extra></extra>" },
      { x: rx, y: ry, mode: "lines", name: "Real months", line: { color: css("--muted"), width: 1 }, opacity: 0.6, hoverinfo: "skip" },
    ];
    const i = month.value === "" ? -1 : Number(month.value);
    if (i >= 0) {
      const y = D.real[i];
      traces.push({ x: days.slice(0, y.length), y, mode: "lines+markers", name: D.dates[i],
        line: { color: css("--text"), width: 2 }, marker: { size: 8, color: css("--text") },
        hovertemplate: D.dates[i] + ", day %{x}: %{y:.1f}%<extra></extra>" });
    }
    Plotly.react("c-months", traces, {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "closest",
      xaxis: { title: "Trading days after the sale", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Move since the sale (%)", gridcolor: css("--grid"), zeroline: true, zerolinecolor: css("--grid") },
      legend: { orientation: "h", y: narrow() ? -0.3 : -0.2, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  src.addEventListener("change", draw);
  month.addEventListener("change", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
