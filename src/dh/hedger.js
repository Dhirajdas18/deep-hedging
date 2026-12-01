// The trained hedging network, run in the browser: inputs [12 x years left, log(F/K), sold vol,
// trailing 20-day vol (a year), hedge held] -> futures per option (call in [0, 1], put in [-1, 0]).
// Same as dh.net.Hedger: inputs times `scale`, then Linear, SiLU, Linear, SiLU, Linear, sigmoid.
const DH = {
  forward(w, x) {
    let h = x.map((v, i) => v * w.scale[i]);
    w.layers.forEach((L, i) => {
      const out = L.b.map((b, j) => L.W[j].reduce((s, wij, k) => s + wij * h[k], b));
      h = i < w.layers.length - 1 ? out.map((v) => v / (1 + Math.exp(-v))) : out;
    });
    return w.sign / (1 + Math.exp(-h[0]));
  },
  // standard normal CDF (Abramowitz-Stegun 7.1.26 on erf, error < 1.5e-7)
  ncdf(x) {
    const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
    const e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
    return 0.5 * (1 + (x >= 0 ? e : -e));
  },
  // Black-76 delta (futures per option) at forward/strike ratio m, T years, rate r, vol s
  delta(m, T, r, s, kind) {
    const d1 = (Math.log(m) + 0.5 * s * s * T) / (s * Math.sqrt(T));
    return Math.exp(-r * T) * (DH.ncdf(d1) - (kind === "put" ? 1 : 0));
  },
};
if (typeof module !== "undefined") module.exports = DH;
