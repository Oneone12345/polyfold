"""PolyFold 主模型。

对应 AlphaFold2 的三个方法论要点，而不是照搬它的模块：
1. 显式编码对称性 —— 聚合物的对称性是沿链的周期性，用「端口闭环 + 跨单元假想键」表达。
2. 迭代精修（recycling）—— 隐表征 + 上一轮预测回灌，多轮细化。
3. 自带置信度 —— 每个性质同时输出均值与方差，用高斯负对数似然训练。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .chem import ATOM_DIM, BOND_DIM

TASKS: List[str] = ["tg", "rho"]
LOGVAR_MIN, LOGVAR_MAX = -8.0, 8.0


def segment_sum(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    out = x.new_zeros(size, x.size(-1))
    return out.index_add_(0, batch, x)


def segment_max(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    out = x.new_full((size, x.size(-1)), -1e9)
    idx = batch.unsqueeze(-1).expand(-1, x.size(-1))
    out = out.scatter_reduce(0, idx, x, reduce="amax", include_self=True)
    return out


class MPBlock(nn.Module):
    """一层消息传递：先聚合邻居，再用 GRU 门控更新。"""

    def __init__(self, hidden: int, bond_dim: int = BOND_DIM):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        m = self.msg(torch.cat([h[src], h[dst], edge_emb], dim=-1))
        agg = h.new_zeros(h.size(0), h.size(1)).index_add_(0, dst, m)
        return self.norm(h + self.gru(agg, h))


class PolyFold(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        layers: int = 3,
        recycle: int = 2,
        cond_dim: int = 4,
        tasks: Tuple[str, ...] = ("tg", "rho"),
    ):
        super().__init__()
        self.hidden = hidden
        self.recycle = recycle
        self.tasks = tuple(tasks)
        self.embed = nn.Sequential(nn.Linear(ATOM_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.bond_embed = nn.Embedding(BOND_DIM, hidden)
        self.blocks = nn.ModuleList([MPBlock(hidden) for _ in range(layers)])
        self.cond_proj = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        self.recycle_mlp = nn.Sequential(
            nn.Linear(hidden + len(self.tasks), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, 2) for t in self.tasks})

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x, edge_index, edge_type = batch["x"], batch["edge_index"], batch["edge_type"]
        n_graph = int(batch["batch"].max().item()) + 1
        h = self.embed(x)
        e = self.bond_embed(edge_type)
        for block in self.blocks:
            h = block(h, edge_index, e)
        pooled = torch.cat(
            [
                segment_sum(h, batch["batch"], n_graph),
                segment_sum(h, batch["batch"], n_graph) / torch.clamp(
                    segment_sum(torch.ones_like(h[..., :1]), batch["batch"], n_graph), min=1.0
                ),
                segment_max(h, batch["batch"], n_graph),
            ],
            dim=-1,
        )
        cond = self.cond_proj(batch["cond"])
        return self.trunk(torch.cat([pooled, cond], dim=-1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]:
        z = self.encode(batch)
        rounds: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {t: [] for t in self.tasks}
        mu_prev = z.new_zeros(z.size(0), len(self.tasks))
        for r in range(self.recycle + 1):
            if r > 0:
                z = z + self.recycle_mlp(torch.cat([z, mu_prev.detach()], dim=-1))
            mus = []
            for k, t in enumerate(self.tasks):
                out = self.heads[t](z)
                mu = out[:, 0]
                logvar = torch.clamp(out[:, 1], LOGVAR_MIN, LOGVAR_MAX)
                rounds[t].append((mu, logvar))
                mus.append(mu)
            mu_prev = torch.stack(mus, dim=-1)
        return {"rounds": rounds}
