"""Data layer: batching of periodic graphs and the synthetic polymer generator.

The synthetic labels exist only to test the pipeline end to end; they are not data.
Their physical rationale:

1. Fox-Flory: Tg(n) = Tg_inf - K/n.
2. Additivity: aromatic rings stiffen the chain, polar groups add hydrogen bonds
   and dipoles, long side chains add free volume.
3. Non-monotonic side chains: short side chains hinder backbone rotation (Tg up),
   long ones act as internal plasticiser (Tg down).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from .chem import AtomSpec, Graph, build_graph

# log10(n) normalised, n normalised, 1/n, and an availability flag
COND_DIM = 4


@dataclass
class Sample:
    graph: Graph
    n: int | None
    targets: Dict[str, float]
    params: Dict[str, float]

    @property
    def cond(self) -> torch.Tensor:
        if self.n is None:  # real data usually has no molecular weight: mask, do not invent
            return torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        ln = np.log10(max(self.n, 1))
        return torch.tensor(
            [(ln - 1.0) / 1.5, (self.n - 5) / 500.0, 1.0 / max(self.n, 1), 1.0],
            dtype=torch.float32,
        )


def _valence_h(element: str, degree: int, aromatic: bool) -> int:
    if aromatic:
        return 0
    cap = {"C": 4, "N": 3, "O": 2, "S": 2}.get(element, 0)
    return max(0, cap - degree)


def _build_graph(
    n_backbone: int,
    n_arom: int,
    n_polar: int,
    side_len: int,
    rng: np.random.Generator,
    periodic: bool = True,
) -> Graph:
    specs: List[AtomSpec] = []
    bonds: List[tuple] = []

    def add(spec: AtomSpec) -> int:
        specs.append(spec)
        return len(specs) - 1

    add(AtomSpec(element="*", is_port=True, hybridization="UNSPECIFIED"))
    chain = [add(AtomSpec(element="C", hybridization="SP3")) for _ in range(n_backbone)]
    port1 = add(AtomSpec(element="*", is_port=True, hybridization="UNSPECIFIED"))
    bonds.append((0, chain[0], 0))
    for a, b in zip(chain[:-1], chain[1:]):
        bonds.append((a, b, 0))
    bonds.append((chain[-1], port1, 0))

    for _ in range(n_arom):
        anchor = int(rng.choice(chain))
        ring = [add(AtomSpec(element="C", aromatic=True, hybridization="SP2", in_ring=True)) for _ in range(6)]
        bonds.append((anchor, ring[0], 0))
        for a, b in zip(ring, ring[1:]):
            bonds.append((a, b, 3))
        bonds.append((ring[-1], ring[0], 3))

    for _ in range(n_polar):
        anchor = int(rng.choice(chain))
        elem = "O" if rng.random() < 0.6 else "N"
        idx = add(AtomSpec(element=elem, hybridization="SP3"))
        bonds.append((anchor, idx, 0))

    if side_len > 0:
        anchor = int(rng.choice(chain))
        prev = anchor
        for _ in range(side_len):
            idx = add(AtomSpec(element="C", hybridization="SP3"))
            bonds.append((prev, idx, 0))
            prev = idx

    # Backfill degree / hydrogen count / donor-acceptor from the bond list.
    deg = [0] * len(specs)
    for i, j, _ in bonds:
        deg[i] += 1
        deg[j] += 1
    for spec, d in zip(specs, deg):
        spec.degree = d
        spec.n_h = _valence_h(spec.element, d, spec.aromatic)
        spec.donor = spec.element in ("N", "O", "S") and spec.n_h > 0
        spec.acceptor = spec.element in ("N", "O")

    return build_graph(specs, bonds, periodic=periodic)


def _targets(
    params: Dict[str, float], n: int, rng: np.random.Generator, noise: float = 1.0
) -> Dict[str, float]:
    side = params["side_len"]
    side_effect = 9.0 * min(side, 4.0) - 7.0 * max(0.0, side - 4.0)
    tg_inf = (
        210.0
        + 42.0 * params["n_arom"]
        + 26.0 * params["n_polar"]
        + side_effect
        - 6.0 * (params["n_backbone"] - 2)
    )
    tg = tg_inf - 600.0 / max(n, 1) + noise * rng.normal(0, 8.0)
    rho = (
        0.86
        + 0.035 * params["n_arom"]
        + 0.020 * params["n_polar"]
        - 0.004 * params["side_len"]
        + noise * rng.normal(0, 0.010)
    )
    return {"tg": float(tg), "rho": float(rho)}


def make_sample(
    seed: int,
    params: Dict[str, float] | None = None,
    n: int | None = None,
    noise: float = 1.0,
    periodic: bool = True,
) -> Sample:
    rng = np.random.default_rng(seed)
    if params is None:
        params = {
            "n_backbone": float(rng.integers(2, 5)),
            "n_arom": float(rng.integers(0, 3)),
            "n_polar": float(rng.integers(0, 3)),
            "side_len": float(rng.integers(0, 7)),
        }
    if n is None:
        n = int(round(10 ** rng.uniform(np.log10(5), np.log10(500))))
    graph = _build_graph(
        int(params["n_backbone"]),
        int(params["n_arom"]),
        int(params["n_polar"]),
        int(params["side_len"]),
        rng,
        periodic=periodic,
    )
    return Sample(graph=graph, n=n, targets=_targets(params, n, rng, noise=noise), params=dict(params))


def make_dataset(n_samples: int, seed: int = 0, periodic: bool = True) -> List[Sample]:
    return [make_sample(seed * 100003 + i, periodic=periodic) for i in range(n_samples)]


def collate(samples: Sequence[Sample]) -> Dict[str, torch.Tensor]:
    xs, eis, ets, batch, conds = [], [], [], [], []
    targets: Dict[str, List[float]] = {}
    offset = 0
    for bi, s in enumerate(samples):
        x, ei, et = s.graph.to_tensors()
        xs.append(x)
        eis.append(ei + offset)
        ets.append(et)
        batch.append(torch.full((x.size(0),), bi, dtype=torch.long))
        conds.append(s.cond)
        for k, v in s.targets.items():
            targets.setdefault(k, []).append(v)
        offset += x.size(0)
    out = {
        "x": torch.cat(xs),
        "edge_index": torch.cat(eis, dim=1),
        "edge_type": torch.cat(ets),
        "batch": torch.cat(batch),
        "cond": torch.stack(conds),
    }
    for k, v in targets.items():
        out[k] = torch.tensor(v, dtype=torch.float32)
    return out
