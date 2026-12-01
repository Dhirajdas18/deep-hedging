import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from dh import bs, net

JS = Path(__file__).parents[1] / "src" / "dh" / "hedger.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_forward_and_delta_match_python():
    torch.manual_seed(0)
    cases = []
    for kind in ("call", "put"):
        m = net.Hedger(kind)
        x = torch.randn(20, net.N_IN)
        with torch.no_grad():
            y = m(x).tolist()
        cases.append({"w": net.export(m), "x": x.tolist(), "y": y})
    deltas = [(m, T, s, k, float(bs.delta(m, 1.0, T, 0.065, s, k)))
              for m in (0.93, 1.0, 1.05) for T in (2 / 365, 0.08) for s in (0.1, 0.3)
              for k in ("call", "put")]
    script = (f"const DH = require({json.dumps(str(JS))});"
              f"const C = {json.dumps(cases)}; const D = {json.dumps(deltas)};"
              "console.log(JSON.stringify({f: C.map(c => c.x.map(x => DH.forward(c.w, x))),"
              "d: D.map(([m, T, s, k]) => DH.delta(m, T, 0.065, s, k))}));")
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True,
                                    check=True).stdout)
    for c, f in zip(cases, out["f"], strict=True):
        assert np.allclose(f, c["y"], atol=1e-6)
    assert np.allclose(out["d"], [d[-1] for d in deltas], atol=1e-6)
