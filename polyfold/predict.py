"""Inference entry point: repeat-unit SMILES -> property prediction + calibrated interval.

The checkpoint carries its own task list and condition dimension, so synthetic-data
weights and real-data weights run through exactly the same code path.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .chem import HAS_RDKIT, polymer_from_smiles
from .data import Sample, collate
from .model import TASKS, PolyFold

BANNER = "PolyFold - polymer property prediction"


def load(model_path: str):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    if "cond_dim" not in cfg:  # older checkpoints: infer from the projection layer
        cfg["cond_dim"] = int(ckpt["state_dict"]["cond_proj.0.weight"].shape[1])
    tasks = tuple(cfg.get("tasks", TASKS))
    model = PolyFold(
        hidden=cfg["hidden"],
        layers=cfg["layers"],
        recycle=cfg["recycle"],
        cond_dim=cfg["cond_dim"],
        tasks=tasks,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    stats = ckpt["stats"]
    if isinstance(stats, (tuple, list)):  # single-task checkpoints store (mean, std)
        stats = {tasks[0]: tuple(stats)}
    calib = None
    name = os.path.basename(model_path).replace("model", "calibration").replace(".pt", ".json")
    calib_path = os.path.join(os.path.dirname(model_path), name)
    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as f:
            calib = json.load(f)
    return model, stats, calib


@torch.no_grad()
def run(
    model: PolyFold, stats, calib, smiles: str, n: Optional[int]
) -> Dict[str, Tuple[float, float, float, float]]:
    graph = polymer_from_smiles(smiles)
    sample = Sample(graph=graph, n=n, targets={t: 0.0 for t in model.tasks}, params={})
    batch = collate([sample])
    if model.cond_proj[0].in_features == 3:  # legacy 3-d condition: drop the mask bit
        batch["cond"] = batch["cond"][:, :3]
    out = model(batch)
    res = {}
    for t in model.tasks:
        mu, logvar = out["rounds"][t][-1]
        m, s = stats[t]
        mean = float(mu.item()) * s + m
        raw = float(np.exp(0.5 * logvar.item())) * s
        c = calib.get(t, {}) if calib else {}
        q68, q95 = c.get("q68", 1.0), c.get("q95", 2.0)
        res[t] = (mean, raw, raw * q68, raw * q95)
    return res


def render(smiles: str, n: Optional[int], res) -> str:
    head = f"repeat unit: {smiles}   degree of polymerisation: {n if n else 'not provided (normal for real data)'}"
    lines = [head]
    if "tg" in res:
        tg, raw, s68, s95 = res["tg"]
        lines.append(
            f"  Tg   = {tg:7.1f} K ({tg - 273.15:6.1f} C)   sigma_raw={raw:4.1f} -> sigma_cal={s68:4.1f}\n"
            f"         68%: [{tg - s68:.0f}, {tg + s68:.0f}]   95%: [{tg - s95:.0f}, {tg + s95:.0f}]"
        )
    if "rho" in res:
        rho, raw, s68, s95 = res["rho"]
        lines.append(f"  density = {rho:7.3f} g/cm3   sigma_raw={raw:5.3f} -> sigma_cal={s68:5.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=BANNER)
    ap.add_argument("--smiles", type=str)
    ap.add_argument("--n", type=int, default=0, help="degree of polymerisation; 0 = unknown")
    ap.add_argument("--csv", type=str)
    ap.add_argument(
        "--model",
        type=str,
        default=os.path.join("checkpoints", "model_v05.pt"),
        help="headline checkpoint; a fresh clone has no checkpoints - run scripts.reproduce "
        "and pass --model checkpoints/model_reproduced.pt",
    )
    args = ap.parse_args()
    n = args.n if args.n and args.n > 0 else None

    if not os.path.exists(args.model):
        raise SystemExit(
            f"checkpoint not found: {args.model}\n"
            "Run `python -m scripts.reproduce --fast` first, or pass --model explicitly."
        )

    model, stats, calib = load(args.model)
    print(BANNER)
    print(f"weights: {os.path.basename(args.model)}   tasks: {', '.join(model.tasks)}")
    print(
        f"parser: {'RDKit' if HAS_RDKIT else 'built-in subset'}   "
        f"calibration: {'enabled' if calib else 'disabled (sigma will be optimistic)'}\n"
    )

    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row_n = int(row["n"]) if row.get("n") else None
                print(render(row["smiles"], row_n, run(model, stats, calib, row["smiles"], row_n)))
                print()
    elif args.smiles:
        print(render(args.smiles, n, run(model, stats, calib, args.smiles, n)))
    else:
        print('usage: python -m polyfold.predict --smiles "*CC(c1ccccc1)*"')


if __name__ == "__main__":
    main()
