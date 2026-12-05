"""推理入口：重复单元 SMILES → 性质预测 + 校准后的置信区间。

模型从 checkpoint 里读自己的任务列表和条件维度，因此合成数据权重
（checkpoints/model.pt）与真实数据权重（checkpoints/model_real.pt）用同一套代码。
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

BANNER = "PolyFold · 聚合物性质预测"


def load(model_path: str):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    if "cond_dim" not in cfg:  # 旧权重没有记录，从投影层形状反推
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
    if isinstance(stats, (tuple, list)):  # 单任务权重保存的是 (mean, std)
        stats = {tasks[0]: tuple(stats)}
    calib = None
    name = os.path.basename(model_path).replace("model", "calibration").replace(".pt", ".json")
    calib_path = os.path.join(os.path.dirname(model_path), name)
    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as f:
            calib = json.load(f)
    return model, stats, calib


@torch.no_grad()
def run(model: PolyFold, stats, calib, smiles: str, n: Optional[int]) -> Dict[str, Tuple[float, float, float, float]]:
    graph = polymer_from_smiles(smiles)
    sample = Sample(graph=graph, n=n, targets={t: 0.0 for t in model.tasks}, params={})
    batch = collate([sample])
    if model.cond_proj[0].in_features == 3:  # 旧权重只吃三维条件，截掉掩码位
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
    head = f"重复单元: {smiles}   聚合度: {n if n else '未提供（真实数据常态）'}"
    lines = [head]
    if "tg" in res:
        tg, raw, s68, s95 = res["tg"]
        lines.append(
            f"  Tg   = {tg:7.1f} K ({tg - 273.15:6.1f} °C)   σ_raw={raw:4.1f} → σ_cal={s68:4.1f}\n"
            f"         68%:[{tg - s68:.0f}, {tg + s68:.0f}]   95%:[{tg - s95:.0f}, {tg + s95:.0f}]"
        )
    if "rho" in res:
        rho, raw, s68, s95 = res["rho"]
        lines.append(f"  密度 = {rho:7.3f} g/cm³   σ_raw={raw:5.3f} → σ_cal={s68:5.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=BANNER)
    ap.add_argument("--smiles", type=str)
    ap.add_argument("--n", type=int, default=0, help="聚合度；0 表示未知（真实数据模型应当用 0）")
    ap.add_argument("--csv", type=str)
    ap.add_argument("--model", type=str, default=os.path.join("checkpoints", "model_v04.pt"))
    args = ap.parse_args()
    n = args.n if args.n and args.n > 0 else None

    model, stats, calib = load(args.model)
    print(BANNER)
    print(f"权重: {os.path.basename(args.model)}   任务: {', '.join(model.tasks)}")
    print(f"解析器: {'RDKit' if HAS_RDKIT else '内置子集'}   校准: {'已启用' if calib else '未启用（σ 偏小）'}\n")

    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row_n = int(row["n"]) if row.get("n") else None
                print(render(row["smiles"], row_n, run(model, stats, calib, row["smiles"], row_n)))
                print()
    elif args.smiles:
        print(render(args.smiles, n, run(model, stats, calib, args.smiles, n)))
    else:
        print('用法: python -m polyfold.predict --smiles "*CC(c1ccccc1)*"')


if __name__ == "__main__":
    main()
