"""分区 conformal 校准评估。

问题：单一全局分位数在异方差数据上会失灵——v0.3 实测 95% 名义覆盖只有 92.5%，
因为高温区误差显著更大，但模型输出的 σ 没跟上。

做法：按「预测值」分箱，每箱在验证集残差上单独算分位数。
好处是区间宽度随难度自适应；代价是小样本箱的分位数不稳定，需要最小样本保护。
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from .data import Sample
from .realdata import build_real_dataset
from .train_real import predict

LEVELS = (0.68, 0.95)


def fit_bins(resid: np.ndarray, pred: np.ndarray, n_bins: int, min_size: int = 120) -> List[Dict]:
    """按预测值分位数切箱，样本太少的箱与相邻箱合并。"""
    order = np.argsort(pred)
    edges = [float(np.quantile(pred, k / n_bins)) for k in range(1, n_bins)]
    bins = [-np.inf] + edges + [np.inf]

    groups: List[Dict] = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = (pred >= lo) & (pred < hi) if hi != np.inf else (pred >= lo)
        if mask.sum() == 0:
            continue
        groups.append({"lo": lo, "hi": hi, "idx": np.where(mask)[0]})
    # 合并过小的箱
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
        out.append({
            "lo": float(g["lo"]),
            "hi": float(g["hi"]),
            "n": int(len(g["idx"])),
            "q68": float(np.quantile(r, 0.68)),
            "q95": float(np.quantile(r, 0.95)),
            "q68_se": float(np.std(r) / max(np.sqrt(len(r)), 1)),
        })
    return out


def apply_bins(bins: List[Dict], pred: np.ndarray) -> np.ndarray:
    q68 = np.full_like(pred, bins[0]["q68"])
    q95 = np.full_like(pred, bins[0]["q95"])
    for b in bins:
        mask = (pred >= b["lo"]) & (pred < b["hi"]) if b["hi"] != np.inf else (pred >= b["lo"])
        q68[mask] = b["q68"]
        q95[mask] = b["q95"]
    return q68, q95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="checkpoints/model_real.pt")
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--min-size", type=int, default=120)
    ap.add_argument("--out", type=str, default="reports/calibration_binned.json")
    args = ap.parse_args()

    from .predict import load

    model, stats, _ = load(args.model)
    ds = build_real_dataset("data/raw/polybench_Tg.csv")
    val_set, test_set = ds["val"], ds["test"]

    mu_va, sig_va = predict(model, val_set, stats["tg"])
    mu_te, sig_te = predict(model, test_set, stats["tg"])
    y_va = np.array([s.targets["tg"] for s in val_set])
    y_te = np.array([s.targets["tg"] for s in test_set])

    resid_va = np.abs(y_va - mu_va) / np.maximum(sig_va, 1e-6)
    bins = fit_bins(resid_va, mu_va, args.bins, args.min_size)

    q68_g = float(np.quantile(resid_va, 0.68))
    q95_g = float(np.quantile(resid_va, 0.95))

    # 全局
    w68g, w95g = q68_g * sig_te, q95_g * sig_te
    glob = {
        "cov68": float(np.mean(np.abs(y_te - mu_te) <= w68g)),
        "cov95": float(np.mean(np.abs(y_te - mu_te) <= w95g)),
        "width68": float(np.mean(w68g)),
        "width95": float(np.mean(w95g)),
    }
    # 分区
    q68_b, q95_b = apply_bins(bins, mu_te)
    w68b, w95b = q68_b * sig_te, q95_b * sig_te
    binned = {
        "cov68": float(np.mean(np.abs(y_te - mu_te) <= w68b)),
        "cov95": float(np.mean(np.abs(y_te - mu_te) <= w95b)),
        "width68": float(np.mean(w68b)),
        "width95": float(np.mean(w95b)),
    }

    print("=== 全局 vs 分区 conformal（测试集 %d 条，骸架外推）===" % len(y_te))
    print(f"{'':10s} {'68%覆盖':>9s} {'95%覆盖':>9s} {'68%宽度':>9s} {'95%宽度':>9s}")
    print(f"{'全局':10s} {glob['cov68']*100:8.1f}% {glob['cov95']*100:8.1f}% {glob['width68']:8.1f}K {glob['width95']:8.1f}K")
    print(f"{'分区':10s} {binned['cov68']*100:8.1f}% {binned['cov95']*100:8.1f}% {binned['width68']:8.1f}K {binned['width95']:8.1f}K")

    print("\n各箱参数：")
    for b in bins:
        print(f"  预测 {b['lo']:7.1f}–{b['hi']:7.1f} K  n={b['n']:4d}  q68={b['q68']:.2f}  q95={b['q95']:.2f}")

    payload = {"global": glob, "binned": binned, "bins": bins, "n_test": int(len(y_te))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
