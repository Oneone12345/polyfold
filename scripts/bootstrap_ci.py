"""Bootstrap confidence interval for the headline test MAE.

The README quotes a 95% CI of roughly [30.3, 35.4] K for the v0.4 model. Until
now that interval existed only as prose: no script, no artifact. This closes the
gap, and it also prints the interval for every archived checkpoint so that the
"marginally better than XGBoost" claim can be read against a real error bar.

Usage:
    python -m scripts.bootstrap_ci                     # v0.4, writes reports/bootstrap_ci.json
    python -m scripts.bootstrap_ci --model checkpoints/model.pt --report ...
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np

from polyfold.predict import load
from polyfold.realdata import DEFAULT_SPLIT_ORDER, clean, load_tg, scaffold_split, to_samples
from polyfold.train_real import predict

DEFAULT_MODELS = [
    ("v0.3", "checkpoints/model_real.pt"),
    ("v0.4 (headline)", "checkpoints/model_v04.pt"),
    ("v0.5", "checkpoints/model_v05.pt"),
]


def interval(err: np.ndarray, n_boot: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(err)
    means = np.array([err[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mae": float(err.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci95_width": float(hi - lo),
        "median_boot": float(np.median(means)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap CI for test MAE.")
    ap.add_argument("--model", type=str, default="checkpoints/model_v04.pt")
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument("--split", type=str, default=DEFAULT_SPLIT_ORDER, choices=["legacy", "random"])
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="reports/bootstrap_ci.json")
    args = ap.parse_args()

    data, _ = clean(load_tg(args.data))
    _tr, _va, te, info = scaffold_split(data, seed=args.seed, order=args.split)
    test_set = to_samples(te)
    y = np.array([s.targets["tg"] for s in test_set])

    results: Dict[str, Dict] = {}
    seen = set()
    for name, path in DEFAULT_MODELS + [("requested", args.model)]:
        if not os.path.exists(path) or path in seen:
            continue
        seen.add(path)
        model, stats, _ = load(path)
        mu, _sig = predict(model, test_set, stats["tg"])
        results[name] = {"model": path, **interval(np.abs(mu - y), args.bootstrap, args.seed)}
        r = results[name]
        print(
            f"{name:18s} {r['mae']:6.2f} K   95% CI [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]"
            f"   width {r['ci95_width']:.2f}"
        )

    payload = {
        "n_test": int(len(y)),
        "split": info,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "note": (
            "percentile bootstrap over test rows; single checkpoint per row, so this interval "
            "covers test-set sampling noise only, not training-seed variance"
        ),
        "models": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
