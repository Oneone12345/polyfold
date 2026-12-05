"""Self-supervised pretraining on 995,799 unlabelled polymer SMILES.

The task is deliberately the simplest one available: mask 15% of atoms and let the
model infer the element from its neighbours. No bond prediction, no contrastive
learning. First answer a more basic question: **is this corpus useful at all?**

It is not judged by how far the pretraining loss drops, but by whether it saves a
few K on the harder downstream exam: scaffold hold-out Tg prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from .chem import ATOM_DIM, BOND_DIM, ELEMENTS, HAS_RDKIT, molecule_graph
from .model import PolyFold

MASK_RATE = 0.15


def load_corpus(path: str, limit: int, seed: int = 0) -> List:
    smis: List[str] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smis.append(row["SMILES"])
    rng = np.random.default_rng(seed)
    if limit and limit < len(smis):
        idx = rng.choice(len(smis), size=limit, replace=False)
        smis = [smis[i] for i in idx]
    graphs = []
    bad = 0
    for s in smis:
        try:
            graphs.append(molecule_graph(s))
        except Exception:
            bad += 1
    print(f"  corpus loaded: {len(graphs)} usable, {bad} unparsable")
    return graphs


def collate_graphs(graphs: List) -> Dict[str, torch.Tensor]:
    xs, eis, ets, batch = [], [], [], []
    off = 0
    for bi, g in enumerate(graphs):
        x, ei, et = g.to_tensors()
        xs.append(x)
        eis.append(ei + off)
        ets.append(et)
        batch.append(torch.full((x.size(0),), bi, dtype=torch.long))
        off += x.size(0)
    return {
        "x": torch.cat(xs),
        "edge_index": torch.cat(eis, dim=1),
        "edge_type": torch.cat(ets),
        "batch": torch.cat(batch),
    }


class MaskedAtomModel(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.backbone = PolyFold(hidden=hidden, layers=layers, recycle=0, tasks=("tg",))
        self.mask_token = nn.Parameter(torch.zeros(hidden))
        self.head = nn.Linear(hidden, len(ELEMENTS))

    def forward(self, batch, mask):
        h = self.backbone.embed(batch["x"])
        h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        e = self.backbone.bond_embed(batch["edge_type"])
        for blk in self.backbone.blocks:
            h = blk(h, batch["edge_index"], e)
        return self.head(h[mask])


def main() -> None:
    ap = argparse.ArgumentParser(description="Masked-atom pretraining on unlabelled polymers.")
    ap.add_argument("--rows", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--corpus", type=str, default="data/raw/PI1M_v2.csv")
    ap.add_argument("--out", type=str, default="checkpoints/pretrained.pt")
    args = ap.parse_args()

    if not HAS_RDKIT:
        raise SystemExit("RDKit is required")

    t0 = time.time()
    print(f"sampling {args.rows} rows from {os.path.basename(args.corpus)}")
    graphs = load_corpus(args.corpus, args.rows)
    model = MaskedAtomModel(args.hidden, args.layers)
    n_par = sum(p.numel() for p in model.backbone.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    n_elem = len(ELEMENTS)

    tot, cnt, acc = 0.0, 0.0, 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(graphs))
        tot, cnt, acc = 0.0, 0, 0
        for s0 in range(0, len(idx), args.batch):
            gs = [graphs[i] for i in idx[s0 : s0 + args.batch]]
            if not gs:
                continue
            b = collate_graphs(gs)
            n = b["x"].size(0)
            mask = torch.rand(n) < MASK_RATE
            if mask.sum() < 2:
                continue
            target = b["x"][:, :n_elem].argmax(dim=-1)
            logits = model(b, mask)
            loss = nn.functional.cross_entropy(logits, target[mask])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * int(mask.sum())
            cnt += int(mask.sum())
            acc += int((logits.argmax(-1) == target[mask]).sum())
        sched.step()
        print(
            f"  epoch {ep}  loss {tot/max(cnt,1):.4f}  element accuracy {acc/max(cnt,1)*100:.1f}%"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    enc = {
        k.replace("backbone.", "", 1): v
        for k, v in model.state_dict().items()
        if k.startswith(("backbone.embed", "backbone.bond_embed", "backbone.blocks"))
    }
    torch.save(
        {
            "encoder": enc,
            "config": {"hidden": args.hidden, "layers": args.layers},
            "corpus_rows": len(graphs),
            "epochs": args.epochs,
        },
        args.out,
    )
    meta = {
        "rows": len(graphs),
        "epochs": args.epochs,
        "n_params_encoder": n_par,
        "final_loss": tot / max(cnt, 1),
        "final_acc": acc / max(cnt, 1),
        "time_sec": round(time.time() - t0, 1),
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/pretrain.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nencoder saved to {args.out} ({n_par} parameters), elapsed {meta['time_sec']}s")


if __name__ == "__main__":
    main()
