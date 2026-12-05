"""Training and evaluation on experimental Tg.

Three differences from the synthetic-data trainer:

1. Single task (only Tg has real labels).
2. No degree of polymerisation -> the condition vector carries a mask, instead of
   inventing a number.
3. The test set is a scaffold hold-out (Bemis-Murcko groups), which is much
   harder than a random split.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from .data import Sample, collate
from .model import PolyFold
from .realdata import DEFAULT_SPLIT_ORDER, build_real_dataset

TASK = "tg"


def _y(samples: List[Sample]) -> np.ndarray:
    return np.array([s.targets[TASK] for s in samples], dtype=np.float64)


@torch.no_grad()
def predict(model, samples, stats) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    batch = collate(samples)
    if model.cond_proj[0].in_features == 3:
        # legacy checkpoints predate the "n was provided" mask bit
        batch["cond"] = batch["cond"][:, :3]
    out = model(batch)
    mu, logvar = out["rounds"][TASK][-1]
    m, s = stats
    return mu.numpy() * s + m, np.exp(0.5 * logvar.numpy()) * s


def train(cfg, train_set, val_set):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    ytr = _y(train_set)
    stats = (float(ytr.mean()), float(ytr.std()))
    phys = []
    if getattr(cfg, "physics", 0.0) > 0:
        from .foxflory import build_physics_samples

        phys = build_physics_samples()
        print(
            f"  physics prior: {len(phys)} Fox-Flory curve points "
            f"({len(phys)//11} polymers x 11 degrees of polymerisation)"
        )
    model = PolyFold(
        hidden=cfg.hidden, layers=cfg.layers, recycle=cfg.recycle, cond_dim=4, tasks=(TASK,)
    )
    if getattr(cfg, "init", None):
        ckpt = torch.load(cfg.init, map_location="cpu", weights_only=False)
        enc = ckpt.get("encoder", ckpt)
        missing, unexpected = model.load_state_dict(enc, strict=False)
        loaded = [k for k in enc if k in model.state_dict()]
        print(
            f"  pretrained init: loaded {len(loaded)} tensors "
            f"(embed/bond_embed/blocks); the rest is randomly initialised"
        )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))

    best = (1e9, None)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        idx = np.random.permutation(len(train_set))
        for start in range(0, len(idx), cfg.batch):
            chunk = [train_set[i] for i in idx[start : start + cfg.batch]]
            batch = collate(chunk)
            out = model(batch)
            y = (batch[TASK] - stats[0]) / stats[1]
            loss = torch.tensor(0.0)
            rounds = out["rounds"][TASK]
            for r, (mu, logvar) in enumerate(rounds):
                w = 1.0 if r == len(rounds) - 1 else 0.5
                loss = loss + w * (0.5 * (logvar + (y - mu) ** 2 / torch.exp(logvar))).mean()

            pidx = None
            pb = None
            py = None
            if phys:
                pidx = np.random.randint(0, len(phys), size=min(32, len(phys)))
                pb = collate([phys[i] for i in pidx])
                py = (pb[TASK] - stats[0]) / stats[1]
                if cfg.physics_mode == "loss":
                    # Correct reading of "soft constraint": one backward pass, one
                    # update, physics only rescales the gradient contribution.
                    po = model(pb)
                    pmu, _ = po["rounds"][TASK][-1]
                    ploss = ((pmu - py) ** 2).mean()
                    loss = loss + cfg.physics * ploss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if phys and cfg.physics_mode == "step":
                # Legacy behaviour, kept only for artifact compatibility: a second,
                # independent optimizer step on the physics batch. The graph of the
                # main step is already freed, so this forward pass has to be redone
                # here; reusing the earlier one raised "a variable needed for gradient
                # computation has been modified by an inplace operation" and made the
                # mode unusable on torch >= 2.5.
                opt.zero_grad()
                pmu2, _ = model(pb)["rounds"][TASK][-1]
                ploss2 = ((pmu2 - py) ** 2).mean()
                (cfg.physics * ploss2).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        sched.step()
        if epoch % 5 == 0 or epoch == cfg.epochs:
            p, _ = predict(model, val_set, stats)
            mae = float(np.mean(np.abs(p - _y(val_set))))
            if mae < best[0]:
                best = (mae, {k: v.clone() for k, v in model.state_dict().items()})
            print(f"  epoch {epoch:3d}  val MAE {mae:6.2f} K  (best {best[0]:6.2f})")
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model, stats, best[0]


def _provenance(init_path: str) -> Dict:
    """Everything needed to tell two runs apart in six months."""
    prov = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "argv": sys.argv,
    }
    try:
        prov["rdkit"] = __import__("rdkit").__version__
    except Exception:
        prov["rdkit"] = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        prov["git_commit"] = res.stdout.strip() or None
    except Exception:
        prov["git_commit"] = None
    if init_path and os.path.exists(init_path):
        try:
            ck = torch.load(init_path, map_location="cpu", weights_only=False)
            prov["pretrain"] = {
                "path": init_path,
                "config": ck.get("config"),
                "corpus_rows": ck.get("corpus_rows"),
                "epochs": ck.get("epochs"),
            }
        except Exception:
            prov["pretrain"] = {"path": init_path}
    return prov


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PolyFold on experimental Tg.")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--recycle", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument("--init", type=str, default="", help="pretrained encoder; empty = from scratch")
    ap.add_argument("--out", type=str, default="checkpoints/model.pt")
    ap.add_argument("--report", type=str, default="reports/real_metrics.json")
    ap.add_argument("--physics", type=float, default=0.0, help="Fox-Flory prior weight; 0 disables")
    ap.add_argument(
        "--physics-mode",
        type=str,
        default="step",
        choices=["step", "loss"],
        help="'step' = legacy auxiliary optimizer step; 'loss' = term inside the main loss",
    )
    ap.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT_ORDER,
        choices=["legacy", "random"],
        help="'legacy' reproduces the archived numbers; 'random' is the recommended protocol",
    )
    ap.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="seed for the scaffold group shuffle; defaults to --seed. Set it to hold the split fixed while the init seed varies",
    )
    args = ap.parse_args()

    class C:
        pass

    cfg = C()
    cfg.epochs, cfg.batch, cfg.hidden, cfg.layers, cfg.lr, cfg.seed = (
        args.epochs,
        args.batch,
        args.hidden,
        args.layers,
        args.lr,
        args.seed,
    )
    cfg.recycle = args.recycle
    cfg.init = args.init
    cfg.physics = args.physics
    cfg.physics_mode = args.physics_mode

    t0 = time.time()
    split_seed = args.seed if args.split_seed is None else args.split_seed
    ds = build_real_dataset(args.data, order=args.split, seed=split_seed)
    train_set, val_set, test_set = ds["train"], ds["val"], ds["test"]
    print(
        f"real data: train {len(train_set)} / val {len(val_set)} / test {len(test_set)} "
        f"(split={args.split})"
    )

    model, stats, best_val = train(cfg, train_set, val_set)

    y_te = _y(test_set)
    mu_te, sig_te = predict(model, test_set, stats)
    err = np.abs(mu_te - y_te)
    mae = float(err.mean())
    rmse = float(np.sqrt(np.mean((mu_te - y_te) ** 2)))
    ss_res = float(np.sum((mu_te - y_te) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    r2 = 1 - ss_res / max(ss_tot, 1e-9)

    # baseline: median of the training set
    base_med = float(np.median(_y(train_set)))
    base_mae = float(np.mean(np.abs(y_te - base_med)))

    # conformal: calibrate on validation residuals
    mu_va, sig_va = predict(model, val_set, stats)
    resid = np.abs(_y(val_set) - mu_va) / np.maximum(sig_va, 1e-6)
    q68, q95 = float(np.quantile(resid, 0.68)), float(np.quantile(resid, 0.95))
    cov68 = float(np.mean(np.abs(mu_te - y_te) <= q68 * sig_te))
    cov95 = float(np.mean(np.abs(mu_te - y_te) <= q95 * sig_te))

    # error by temperature window
    bins = [(0, 250), (250, 400), (400, 550), (550, 1000)]
    per_bin = {}
    for lo, hi in bins:
        mask = (y_te >= lo) & (y_te < hi)
        if mask.sum() > 0:
            per_bin[f"{lo}-{hi}K"] = {"n": int(mask.sum()), "mae": float(err[mask].mean())}

    print("\n=== real-data extrapolation test ===")
    print(f"  MAE  = {mae:.2f} K   RMSE = {rmse:.2f} K   R2 = {r2:.4f}")
    print(
        f"  training-median baseline MAE = {base_mae:.2f} K "
        f"(relative improvement {100*(1-mae/base_mae):.1f}%)"
    )
    print(f"  interval coverage: 68% -> {cov68*100:.1f}%   95% -> {cov95*100:.1f}%")
    print(f"  per-bin error: {json.dumps(per_bin, ensure_ascii=False)}")

    fox = None
    if cfg.physics > 0:
        from .foxflory import inspect as fox_inspect

        print("\n=== Fox-Flory recovery (did the prior teach the n dependence?) ===")

        def _one(s):
            return float(predict(model, [s], stats)[0][0])

        fox = fox_inspect(_one)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "stats": stats,
            "config": {
                "hidden": cfg.hidden,
                "layers": cfg.layers,
                "recycle": cfg.recycle,
                "cond_dim": 4,
                "tasks": [TASK],
            },
        },
        args.out,
    )
    calib_path = os.path.join(
        os.path.dirname(args.out),
        os.path.basename(args.out).replace("model_", "calibration_").replace(".pt", ".json"),
    )
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump({TASK: {"q68": q68, "q95": q95}}, f, indent=2)

    report = {
        "data": ds["report"],
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_val_mae": best_val,
        "test": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "baseline_median_mae": base_mae,
            "improvement_pct": 100 * (1 - mae / base_mae),
        },
        "coverage": {"68": cov68, "95": cov95},
        "per_bin": per_bin,
        "train_time_sec": round(time.time() - t0, 1),
        "physics_weight": cfg.physics,
        "physics_mode": cfg.physics_mode,
        "split": args.split,
        "seed": args.seed,
        "split_seed": split_seed,
        "fox_flory": fox,
        "provenance": _provenance(cfg.init),
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nelapsed {report['train_time_sec']}s")


if __name__ == "__main__":
    main()
