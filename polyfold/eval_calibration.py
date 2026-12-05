"""Partitioned conformal calibration, reported without cherry-picking.

Problem: a single global quantile mis-covers heteroscedastic data. v0.3 measured
92.5% coverage at a nominal 95%, because high-Tg residuals are much larger while
the predicted sigma did not follow.

Fix: bin by predicted value and take a separate quantile per bin. Interval width
then adapts to difficulty; the cost is noisier quantiles in small bins, hence a
minimum bin size.

Reporting rule (added after review)
-----------------------------------
Three schemes are computed on the same val/test pair: global, value-binned and
similarity-binned. All three are printed side by side with both coverage **and
width**. No scheme is selected here: coverage can always be bought by widening
the interval, so a coverage number without a width number is not a result.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np

from .realdata import DEFAULT_SPLIT_ORDER, build_real_dataset, clean, load_tg, scaffold_split
from .train_real import predict

LEVELS = (0.68, 0.95)


def fit_bins(resid: np.ndarray, pred: np.ndarray, n_bins: int, min_size: int = 120) -> List[Dict]:
    """Bin by predicted-value quantiles; merge bins that are too small."""
    edges = [float(np.quantile(pred, k / n_bins)) for k in range(1, n_bins)]
    bins = [-np.inf] + edges + [np.inf]

    groups: List[Dict] = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = (pred >= lo) & (pred < hi) if hi != np.inf else (pred >= lo)
        if mask.sum() == 0:
            continue
        groups.append({"lo": lo, "hi": hi, "idx": np.where(mask)[0]})

    merged: List[Dict] = []
    for g in groups:
        if merged and len(g["idx"]) < min_size:
            merged[-1]["idx"] = np.concatenate([merged[-1]["idx"], g["idx"]])
            merged[-1]["hi"] = g["hi"]
        elif merged and len(merged[-1]["idx"]) < min_size:
            merged[-1]["idx"] = np.concatenate([merged[-1]["idx"], g["idx"]])
            merged[-1]["hi"] = g["hi"]
        else:
            merged.append(g)

    out = []
    for g in merged:
        r = resid[g["idx"]]
        out.append(
            {
                "lo": float(g["lo"]),
                "hi": float(g["hi"]),
                "n": int(len(g["idx"])),
                "q68": float(np.quantile(r, 0.68)),
                "q95": float(np.quantile(r, 0.95)),
                # sampling error of q68; reported so that bin-level claims can be judged
                "q68_se": float(np.std(r) / max(np.sqrt(len(r)), 1)),
            }
        )
    return out


def apply_bins(bins: List[Dict], pred: np.ndarray):
    q68 = np.full_like(pred, bins[0]["q68"])
    q95 = np.full_like(pred, bins[0]["q95"])
    for b in bins:
        mask = (pred >= b["lo"]) & (pred < b["hi"]) if b["hi"] != np.inf else (pred >= b["lo"])
        q68[mask] = b["q68"]
        q95[mask] = b["q95"]
    return q68, q95


def summarise(y, mu, wrap68, wrap95) -> Dict[str, float]:
    return {
        "cov68": float(np.mean(np.abs(y - mu) <= wrap68)),
        "cov95": float(np.mean(np.abs(y - mu) <= wrap95)),
        "width68": float(np.mean(wrap68)),
        "width95": float(np.mean(wrap95)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Global vs partitioned conformal calibration.")
    ap.add_argument(
        "--model",
        type=str,
        default="checkpoints/model_v04.pt",
        help="default is the headline (v0.4) checkpoint; the archived calibration_binned.json "
        "came from checkpoints/model_real.pt (v0.3)",
    )
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--min-size", type=int, default=120)
    ap.add_argument(
        "--split", type=str, default=DEFAULT_SPLIT_ORDER, choices=["legacy", "random"]
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="reports/calibration_binned.json")
    args = ap.parse_args()

    from .ood import similarity_calibration
    from .predict import load
    from .realdata import to_samples

    model, stats, _ = load(args.model)
    data, _ = clean(load_tg(args.data))
    train, val, test, _info = scaffold_split(data, seed=args.seed, order=args.split)

    val_set, test_set = to_samples(val), to_samples(test)
    mu_va, sig_va = predict(model, val_set, stats["tg"])
    mu_te, sig_te = predict(model, test_set, stats["tg"])
    y_va = np.array([s.targets["tg"] for s in val_set])
    y_te = np.array([s.targets["tg"] for s in test_set])

    resid_va = np.abs(y_va - mu_va) / np.maximum(sig_va, 1e-6)
    bins = fit_bins(resid_va, mu_va, args.bins, args.min_size)

    q68_g = float(np.quantile(resid_va, 0.68))
    q95_g = float(np.quantile(resid_va, 0.95))
    glob = summarise(y_te, mu_te, q68_g * sig_te, q95_g * sig_te)

    q68_b, q95_b = apply_bins(bins, mu_te)
    binned = summarise(y_te, mu_te, q68_b * sig_te, q95_b * sig_te)

    sim = similarity_calibration(model, stats["tg"], train, val, test)["test"]
    simm = {
        "cov68": sim["cov68"],
        "cov95": sim["cov95"],
        "width68": sim["width68"],
        "width95": sim["width95"],
    }

    print(f"=== conformal schemes on the same test set ({len(y_te)} rows, scaffold hold-out) ===")
    print(f"{'scheme':<14}{'cov68':>8s}{'cov95':>8s}{'w68 (K)':>9s}{'w95 (K)':>9s}")
    for name, d in (("global", glob), ("value-binned", binned), ("similarity", simm)):
        print(
            f"{name:<14}{d['cov68']*100:7.1f}%{d['cov95']*100:7.1f}%"
            f"{d['width68']:9.1f}{d['width95']:9.1f}"
        )
    print("\nAll three schemes are reported; none is selected. A coverage gain that")
    print("comes with a proportionally larger width is not an improvement.")

    print("\nbin parameters (value-binned):")
    for b in bins:
        print(
            f"  predicted {b['lo']:7.1f}-{b['hi']:7.1f} K  n={b['n']:4d}  "
            f"q68={b['q68']:.2f} (+/-{b['q68_se']:.2f})  q95={b['q95']:.2f}"
        )

    payload = {
        "global": glob,
        "value_binned": binned,
        "similarity_binned": simm,
        "bins": bins,
        "n_test": int(len(y_te)),
        "model": args.model,
        "split": args.split,
        "note": "all schemes reported; coverage must be read together with width",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
