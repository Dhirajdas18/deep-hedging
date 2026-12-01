"""The once-only check on 2021-2026: a guard that lets it run once with the pinned networks, and
the paired block-bootstrap test of the rule in runs/check.json."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

CHECK = Path("runs/check.json")


def weights_sha(w: dict) -> str:
    return hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()


def claim(path: Path, weights: dict) -> dict:
    """Mark a pending check as running (so a crash still blocks a second run); refuse otherwise or
    when the networks differ from the pinned ones. Returns the rule."""
    rule = json.loads(path.read_text(encoding="utf-8"))
    if rule.get("status") != "pending":
        raise RuntimeError(f"the check has status {rule.get('status')!r}: it runs once only")
    if weights_sha(weights) != rule["weights_sha256"]:
        raise RuntimeError("the networks differ from the ones pinned in the check file")
    rule["status"] = "running"
    _save(path, rule)
    return rule


def _save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def block_p(d: np.ndarray, block: int = 3, draws: int = 10_000, seed: int = 20261201) -> float:
    """One-sided p of mean(d) > 0: moving blocks of `block` months from the centred series, as many
    as cover len(d); p = share of resampled means at or above the observed mean."""
    d = np.asarray(d, float)
    n = len(d)
    c = d - d.mean()
    k = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(draws, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return float((c[idx].mean(axis=1) >= d.mean()).mean())


def load_net(kind: str, w: dict):
    """A Hedger holding exactly the exported weights w."""
    from dh import net, reports

    model = net.Hedger(kind)
    reports._load_weights(model, w)
    return model
