(() => {
  const D = JSON.parse(document.getElementById("dh-nocost").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const $ = (id) => document.getElementById(id);
  const R = 0.065;
  const xs = Array.from({ length: 81 }, (_, i) => -8 + 0.2 * i);  // % above the strike
  function num(el, lo, hi, dflt) {
    const v = Number(el.value);
    return Number.isFinite(v) && v >= lo && v <= hi ? v : dflt;
  }
  function draw() {
    const kind = $("nc-kind").value, world = $("nc-world").value;
    const days = num($("nc-days"), 1, 45, 20), vol = num($("nc-vol"), 5, 40, 13) / 100;
    const T = days / 365, w = D.weights[world + "|" + kind];
    const net = xs.map((p) => DH.forward(w, [12 * T, Math.log(1 + p / 100), vol, vol, 0]));
    const delta = xs.map((p) => DH.delta(1 + p / 100, T, R, vol, kind));
    Plotly.react("c-nocost", [
      { x: xs, y: delta, mode: "lines", name: "Black–76 delta", line: { color: css("--muted"), width: 3 },
        hovertemplate: "%{x:.1f}% above: delta %{y:.3f}<extra></extra>" },
      { x: xs, y: net, mode: "lines", name: "Network", line: { color: css("--accent"), width: 2 },
        hovertemplate: "%{x:.1f}% above: network %{y:.3f}<extra></extra>" },
    ], {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 110 : 64 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "x unified",
      xaxis: { title: "NIFTY futures above the strike (%)", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Futures held per option", gridcolor: css("--grid"), zeroline: true, zerolinecolor: css("--grid") },
      legend: { orientation: "h", y: narrow() ? -0.35 : -0.25, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  ["nc-kind", "nc-world", "nc-days", "nc-vol"].forEach((id) => $(id).addEventListener("input", draw));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
