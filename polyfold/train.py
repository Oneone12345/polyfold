"""Synthetic-data training, calibration and the four validation experiments.

This module exists to test the pipeline on data whose labels are known by
construction. It is not evidence about polymers; see train_real.py for that.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from .calibration import calibrate_all, coverage
from .data import Sample, collate, make_dataset, make_sample
from .model import TASKS, PolyFold


@dataclass
class Config:
    epochs: int = 120
    n_train: int = 2000
    n_val: int = 400
    batch: int = 64
    hidden: int = 64
    layers: int = 3
    recycle: int = 2
    lr: float = 3e-3
    periodic: bool = True
    loss: str = "nll"  # nll | mse
    seed: int = 0


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 0.5 * (logvar + (y - mu) ** 2 / torch.exp(logvar))


def to_tensor(samples: List[Sample]) -> Dict[str, torch.Tensor]:
    return collate(samples)


@torch.no_grad()
def predict_arrays(
    model: PolyFold, samples: List[Sample], stats: Dict[str, Tuple[float, float]]
) -> Dict[str, np.ndarray]:
    model.eval()
    out = model(to_tensor(samples))
    res: Dict[str, np.ndarray] = {}
    for t in TASKS:
        mu, logvar = out["rounds"][t][-1]
        m, s = stats[t]
        res[t] = mu.numpy() * s + m
        res[f"{t}_sigma"] = np.exp(0.5 * logvar.numpy()) * s
    return res


def train_model(
    cfg: Config, train_set: List[Sample], val_set: List[Sample], verbose: bool = True
):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    stats: Dict[str, Tuple[float, float]] = {}
    for t in TASKS:
        arr = np.array([s.targets[t] for s in train_set])
        stats[t] = (float(arr.mean()), float(arr.std()))

    model = PolyFold(hidden=cfg.hidden, layers=cfg.layers, recycle=cfg.recycle)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        idx = np.random.permutation(len(train_set))
        for start in range(0, len(idx), cfg.batch):
            chunk = [train_set[i] for i in idx[start : start + cfg.batch]]
            batch = to_tensor(chunk)
            out = model(batch)
            loss = torch.tensor(0.0)
            n_rounds = len(next(iter(out["rounds"].values())))
            for t in TASKS:
                m, s = stats[t]
                y = (batch[t] - m) / s
                for r, (mu, logvar) in enumerate(out["rounds"][t]):
                    w = 1.0 if r == n_rounds - 1 else 0.5
                    term = gaussian_nll(mu, logvar, y) if cfg.loss == "nll" else (mu - y) ** 2
                    loss = loss + w * term.mean()
            loss = loss / len(TASKS)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if verbose and (epoch % 20 == 0 or epoch == 1):
            pred = predict_arrays(model, val_set, stats)
            mae = np.mean(
                [
                    np.abs(pred[t] - np.array([s.targets[t] for s in val_set])).mean()
                    for t in TASKS
                ]
            )
            print(f"  epoch {epoch:3d}  val mean standardised MAE {mae:.4f}")

    # In MSE mode, fall back to a constant sigma estimated from training residuals,
    # so that "point estimate + fixed error bar" is still a comparable baseline.
    if cfg.loss == "mse":
        pred = predict_arrays(model, train_set, stats)
        for t in TASKS:
            resid = pred[t] - np.array([s.targets[t] for s in train_set])
            pred[f"{t}_sigma"] = np.full_like(resid, resid.std())
    return model, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic-data training run.")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--out", type=str, default=".")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Config(epochs=args.epochs, n_train=args.train, n_val=args.val)
    train_set = make_dataset(cfg.n_train, seed=1, periodic=cfg.periodic)
    val_set = make_dataset(cfg.n_val, seed=2, periodic=cfg.periodic)
    print(f"train={len(train_set)}  val={len(val_set)}")
    model, stats = train_model(cfg, train_set, val_set)

    # Split the held-out set in half so calibration and evaluation never share points.
    half = len(val_set) // 2
    calib_set, test_set = val_set[:half], val_set[half:]
    pred_c = predict_arrays(model, calib_set, stats)
    pred_t = predict_arrays(model, test_set, stats)
    y_c = {t: np.array([s.targets[t] for s in calib_set]) for t in TASKS}
    y_t = {t: np.array([s.targets[t] for s in test_set]) for t in TASKS}
    calib = calibrate_all(
        y_c, {t: pred_c[t] for t in TASKS}, {t: pred_c[f"{t}_sigma"] for t in TASKS}
    )

    print("\n=== A. Convergence and baselines ===")
    for t, unit in (("tg", "K"), ("rho", "g/cm3")):
        mae = float(np.mean(np.abs(pred_t[t] - y_t[t])))
        print(f"  {t:4} MAE = {mae:.3f} {unit}")
    mean_tg = float(np.mean([s.targets["tg"] for s in train_set]))
    print(
        f"  Tg mean baseline MAE = "
        f"{np.mean([abs(s.targets['tg'] - mean_tg) for s in test_set]):.2f} K"
    )

    print("\n=== B. Confidence calibration (before -> after) ===")
    for t in TASKS:
        for level, key in ((0.68, "q68"), (0.95, "q95")):
            before = coverage(y_t[t], pred_t[t], pred_t[f"{t}_sigma"], 1.0, level)
            after = coverage(y_t[t], pred_t[t], pred_t[f"{t}_sigma"], calib[t][key], level)
            print(
                f"  {t:4} {int(level*100)}% interval: {before*100:5.1f}% -> {after*100:5.1f}%  "
                f"(scale q={calib[t][key]:.2f})"
            )

    print("\n=== C. Fox-Flory recovery ===")
    ns = [5, 8, 12, 20, 35, 60, 100, 180, 300, 500]
    fixed = {"n_backbone": 3.0, "n_arom": 1.0, "n_polar": 0.0, "side_len": 0.0}
    sweep = [
        make_sample(seed=777000 + i, params=fixed, n=n, noise=0.0, periodic=cfg.periodic)
        for i, n in enumerate(ns)
    ]
    p = predict_arrays(model, sweep, stats)
    inv = 1.0 / np.array(ns, dtype=float)
    A = np.stack([np.ones_like(inv), inv], axis=1)
    coef, *_ = np.linalg.lstsq(A, p["tg"], rcond=None)
    r2 = 1 - float(np.sum((p["tg"] - A @ coef) ** 2)) / max(
        float(np.sum((p["tg"] - p["tg"].mean()) ** 2)), 1e-9
    )
    print(f"  Tg_inf = {coef[0]:.1f} K (truth 252)   K = {coef[1]:.1f} (truth -600)   R2 = {r2:.4f}")

    print("\n=== D. Side-chain length response ===")
    preds, truth = [], []
    for k in range(8):
        params = {"n_backbone": 3.0, "n_arom": 1.0, "n_polar": 0.0, "side_len": float(k)}
        s = make_sample(seed=888000 + k, params=params, n=100, noise=0.0, periodic=cfg.periodic)
        preds.append(round(float(predict_arrays(model, [s], stats)["tg"][0]), 1))
        truth.append(round(float(s.targets["tg"]), 1))
    print("  model:", preds)
    print("  truth:", truth)

    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "reports"), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "stats": stats,
            "config": {"hidden": cfg.hidden, "layers": cfg.layers, "recycle": cfg.recycle},
        },
        os.path.join(args.out, "checkpoints", "model.pt"),
    )
    with open(os.path.join(args.out, "checkpoints", "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)

    report = {
        "mae": {t: float(np.mean(np.abs(pred_t[t] - y_t[t]))) for t in TASKS},
        "baseline_tg_mae": float(np.mean([abs(s.targets["tg"] - mean_tg) for s in test_set])),
        "coverage_before": {
            t: {str(l): coverage(y_t[t], pred_t[t], pred_t[f"{t}_sigma"], 1.0, l) for l in (0.68, 0.95)}
            for t in TASKS
        },
        "coverage_after": {
            t: {
                str(l): coverage(
                    y_t[t], pred_t[t], pred_t[f"{t}_sigma"], calib[t][f"q{int(l*100)}"], l
                )
                for l in (0.68, 0.95)
            }
            for t in TASKS
        },
        "calibration": calib,
        "fox_flory": {"tg_inf": float(coef[0]), "slope": float(coef[1]), "r2": r2},
        "side_chain": {"pred": preds, "truth": truth},
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "reports", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nelapsed {report['train_time_sec']}s; weights and calibration written.")


if __name__ == "__main__":
    main()
