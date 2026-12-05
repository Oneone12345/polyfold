"""共聚物链级模型（CopoNet）。

要验证的设计主张：**序列结构本身就是信息**。
同一个单体对，做成交替、嵌段、无规共聚物，EA 能差 0.45 eV。
如果模型拿不到 poly_type / fracA，它就不可能区分这三者——这正好可以用消融证明。

结构上这是「类 Evoformer 成对表征」的雏形：
两个单体各自编码 → 拼成对表征 [zA, zB, |zA−zB|, zA⊙zB] → 与链级条件一起过 MLP。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .chem import ATOM_DIM, BOND_DIM, HAS_RDKIT, molecule_graph
from .model import MPBlock, segment_sum

TASKS = ("ea", "ip")
POLY_TYPES = ("alternating", "random", "block")


@dataclass
class CopoSample:
    ga: object
    gb: object
    chain: np.ndarray  # [fracA, fracB, onehot(3)]
    targets: Dict[str, float]


def load_copo(path: str, limit: int = 10000, seed: int = 0) -> Dict[str, List[CopoSample]]:
    rows: List[Dict] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rng = np.random.default_rng(seed)
    if limit and limit < len(rows):
        idx = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[i] for i in idx]

    cache: Dict[str, object] = {}

    def g(smi: str):
        if smi not in cache:
            cache[smi] = molecule_graph(smi)
        return cache[smi]

    groups: Dict[str, List[CopoSample]] = {}
    for r in rows:
        try:
            ga, gb = g(r["monoA"]), g(r["monoB"])
            ea, ip = float(r["EA (eV)"]), float(r["IP (eV)"])
        except Exception:
            continue
        pt = r["poly_type"]
        if pt not in POLY_TYPES:
            continue
        fA, fB = float(r["fracA"]), float(r["fracB"])
        chain = np.array([fA, fB] + [1.0 if pt == t else 0.0 for t in POLY_TYPES], dtype=np.float32)
        key = "|".join(sorted([r["monoA"], r["monoB"]]))
        groups.setdefault(key, []).append(CopoSample(ga, gb, chain, {"ea": ea, "ip": ip}))

    keys = sorted(groups)
    rng.shuffle(keys)
    n = sum(len(v) for v in groups.values())
    out = {"train": [], "val": [], "test": []}
    for k in keys:
        assigned = len(out["train"]) + len(out["val"]) + len(out["test"])
        frac = assigned / max(n, 1)
        bucket = "train" if frac < 0.8 else ("val" if frac < 0.9 else "test")
        out[bucket].extend(groups[k])
    return out


def collate_copo(samples: List[CopoSample]) -> Dict[str, torch.Tensor]:
    def one(gs, key):
        xs, eis, ets, batch = [], [], [], []
        off = 0
        for bi, g in enumerate(gs):
            x, ei, et = g.to_tensors()
            xs.append(x)
            eis.append(ei + off)
            ets.append(et)
            batch.append(torch.full((x.size(0),), bi, dtype=torch.long))
            off += x.size(0)
        return {"x": torch.cat(xs), "edge_index": torch.cat(eis, dim=1),
                "edge_type": torch.cat(ets), "batch": torch.cat(batch)}

    ba = one([s.ga for s in samples], "a")
    bb = one([s.gb for s in samples], "b")
    out = {"a": ba, "b": bb, "chain": torch.tensor(np.stack([s.chain for s in samples]))}
    for t in TASKS:
        out[t] = torch.tensor([s.targets[t] for s in samples], dtype=torch.float32)
    return out


class CopoNet(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 3, use_chain: bool = True):
        super().__init__()
        self.hidden = hidden
        self.use_chain = use_chain
        self.emb = nn.Linear(ATOM_DIM, hidden)
        self.edge_emb = nn.Embedding(BOND_DIM, hidden)
        self.blocks = nn.ModuleList([MPBlock(hidden) for _ in range(layers)])
        chain_dim = 5 if use_chain else 0
        self.pair = nn.Sequential(
            nn.Linear(4 * hidden + chain_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden, 2 * len(TASKS))

    def encode(self, b) -> torch.Tensor:
        h = self.emb(b["x"])
        e = self.edge_emb(b["edge_type"])
        for blk in self.blocks:
            h = blk(h, b["edge_index"], e)
        return segment_sum(h, b["batch"], int(b["batch"].max()) + 1)

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        za, zb = self.encode(batch["a"]), self.encode(batch["b"])
        feat = [za, zb, (za - zb).abs(), za * zb]
        if self.use_chain:
            feat.append(batch["chain"])
        h = self.pair(torch.cat(feat, dim=-1))
        o = self.head(h)
        return {t: (o[:, 2 * i], o[:, 2 * i + 1].clamp(-8, 8)) for i, t in enumerate(TASKS)}


def train(model, tr, va, epochs: int, batch: int, lr: float, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    stats = {t: (float(np.mean([s.targets[t] for s in tr])), float(np.std([s.targets[t] for s in tr]))) for t in TASKS}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best = (1e9, None)
    for ep in range(1, epochs + 1):
        model.train()
        idx = np.random.permutation(len(tr))
        for s0 in range(0, len(idx), batch):
            chunk = [tr[i] for i in idx[s0 : s0 + batch]]
            b = collate_copo(chunk)
            out = model(b)
            loss = torch.tensor(0.0)
            for t in TASKS:
                mu, lv = out[t]
                y = (b[t] - stats[t][0]) / stats[t][1]
                # 消融关注准确度而非校准，用 MSE 更稳：
                # NLL 在「同输入不同标签」的配置下会把 logvar 推向极值并放大梯度
                loss = loss + ((mu - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            mae = evaluate(model, va, stats)
            if mae < best[0]:
                best = (mae, {k: v.clone() for k, v in model.state_dict().items()})
            print(f"    epoch {ep:2d}  val 平均标准化 MAE {mae:.4f}")
    if best[1]:
        model.load_state_dict(best[1])
    return stats, best[0]


@torch.no_grad()
def predict(model, samples, stats):
    model.eval()
    out = model(collate_copo(samples))
    return {t: out[t][0].numpy() * stats[t][1] + stats[t][0] for t in TASKS}


def evaluate(model, samples, stats) -> float:
    p = predict(model, samples, stats)
    vals = []
    for t in TASKS:
        y = np.array([s.targets[t] for s in samples])
        vals.append(float(np.mean(np.abs(p[t] - y)) / stats[t][1]))
    return float(np.mean(vals))


def report(model, samples, stats, tag: str) -> Dict:
    p = predict(model, samples, stats)
    res = {}
    for t in TASKS:
        y = np.array([s.targets[t] for s in samples])
        res[t] = {"mae": float(np.mean(np.abs(p[t] - y))), "rmse": float(np.sqrt(np.mean((p[t] - y) ** 2)))}
    # 按序列类型拆开，看模型是否真的区分三种序列
    by_type = {}
    for k, pt in enumerate(POLY_TYPES):
        m = np.array([s.chain[2 + k] > 0.5 for s in samples])
        if m.sum() > 0:
            by_type[pt] = {
                t: float(np.mean(np.abs(p[t][m] - np.array([s.targets[t] for s in samples])[m]))) for t in TASKS
            }
    res["by_type"] = by_type
    res["n"] = len(samples)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    if not HAS_RDKIT:
        raise SystemExit("需要 RDKit")

    t0 = time.time()
    ds = load_copo("data/raw/polybench_chemprop.csv", limit=args.rows)
    tr, va, te = ds["train"], ds["val"], ds["test"]
    print(f"共聚物样本：train {len(tr)} / val {len(va)} / test {len(te)}（按单体对分组，无泄漏）")

    results = {}
    for tag, use_chain in (("with_chain", True), ("no_chain", False)):
        print(f"\n--- {tag} ---")
        model = CopoNet(args.hidden, args.layers, use_chain=use_chain)
        n_par = sum(p.numel() for p in model.parameters())
        stats, bv = train(model, tr, va, args.epochs, args.batch, args.lr)
        r = report(model, te, stats, tag)
        r["n_params"] = n_par
        r["best_val"] = bv
        results[tag] = r
        print(f"  测试 MAE  EA {r['ea']['mae']:.4f} eV   IP {r['ip']['mae']:.4f} eV")
        print(f"  按序列: " + "  ".join(f"{k} EA {v['ea']:.3f}" for k, v in r["by_type"].items()))
        if use_chain:
            torch.save({"state_dict": model.state_dict(), "stats": stats,
                        "config": {"hidden": args.hidden, "layers": args.layers, "use_chain": True}},
                       "checkpoints/copo.pt")

    base = results["with_chain"]
    ab = results["no_chain"]
    print("\n=== 链级条件消融（测试集 MAE, eV）===")
    for t in TASKS:
        d = (ab[t]["mae"] - base[t]["mae"]) / base[t]["mae"] * 100
        print(f"  {t.upper()}: 有链级 {base[t]['mae']:.4f}  无链级 {ab[t]['mae']:.4f}  退化 {d:5.1f}%")

    os.makedirs("reports", exist_ok=True)
    with open("reports/copo_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "n": {k: len(v) for k, v in ds.items()},
                   "time_sec": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\n用时 {round(time.time()-t0,1)}s")


if __name__ == "__main__":
    main()
