(() => {
  const D = JSON.parse(document.getElementById("dh-choose").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const $ = (id) => document.getElementById(id);
  const run = (x) => x.reduce((a, v) => (a.push((a.length ? a[a.length - 1] : 0) + v), a), []);
  function draw() {
    const r = D.rows[Number($("ch-pick").value)];
    const line = (y, name, color, width) => ({ x: D.dates, y: run(y), mode: "lines", name,
      line: { color, width }, hovertemplate: name + ", %{x}: %{y:.2f}%<extra></extra>" });
    Plotly.react("c-choose", [
      line(D.band, "Delta band", css("--accent-2"), 2),
      line(r.book, r.name, css("--accent"), 2.5),
    ], {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 100 : 60 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "x unified",
      xaxis: { title: "Month sold", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Running total (%)", gridcolor: css("--grid"), zeroline: true, zerolinecolor: css("--grid") },
      legend: { orientation: "h", y: narrow() ? -0.4 : -0.28, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  $("ch-pick").addEventListener("input", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
