"""Fox-Flory physical prior.

Every public Tg dataset lacks molecular weight (DESIGN.md section 11), so ``n`` is
always missing in the real training data. The Fox-Flory constants, however, are
published. They are used to generate "same chain, different length" curves as an
auxiliary regulariser that teaches the n dependence.

This is not fabricated data: the curves come from published fits, not from an
invented formula. The distinction from the synthetic generator matters:

- synthetic labels are an arbitrary formula, so the model learns the formula;
- these are a physical law with literature constants, used only as a soft prior,
  while the real labels remain dominant.

Literature values (RSC Polym. Chem. 2026 educational review, Fig. 7 fits):
  poly(Sty)  Tg_inf = 375.15 K, K = 72,790
  poly(MMA)  Tg_inf = 397.15 K, K = 117,942
  poly(tBA)  Tg_inf = 292.15 K, K = 50,422
Lower-confidence additions (different sources, weak regulariser only):
  PVAc  Tg_inf ~= 303.15 K, K ~= 3.7e5
  PLLA  Tg_inf ~= 331.15 K, K ~= 5.6e5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .chem import from_smiles
from .data import Sample

RDLogger.DisableLog("rdApp.*")

N_GRID = [5, 8, 12, 20, 35, 60, 100, 180, 300, 600, 1200]


@dataclass
class FoxFlory:
    name: str
    smiles: str
    tg_inf_k: float
    k_const: float  # K * g/mol, Tg = Tg_inf - K/Mn
    source: str
    confidence: str = "high"

    def m0(self) -> float:
        """Repeat-unit molar mass.

        Saturating the two ``*`` ports with hydrogen and then subtracting those
        two hydrogens gives the repeat unit. Keeping them would give the monomer
        mass instead: polyethylene would read 30.07 rather than 28.05.
        """
        mol = Chem.MolFromSmiles(self.smiles)
        rw = Chem.RWMol(mol)
        n_dummy = 0
        for atom in rw.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomicNum(1)
                atom.SetNoImplicit(False)
                n_dummy += 1
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        m = Chem.AddHs(m)
        return float(Descriptors.MolWt(m)) - n_dummy * 1.008

    def tg(self, n: float) -> float:
        return self.tg_inf_k - self.k_const / (n * self.m0())


POLYMERS: List[FoxFlory] = [
    FoxFlory("polystyrene (PS)", "*CC(c1ccccc1)*", 375.15, 72790.0, "RSC Polym.Chem. 2026 Fig.7"),
    FoxFlory(
        "poly(methyl methacrylate) (PMMA)", "*CC(C)(C(=O)OC)*", 397.15, 117942.0,
        "RSC Polym.Chem. 2026 Fig.7",
    ),
    FoxFlory(
        "poly(tert-butyl acrylate) (PtBA)", "*CC(C)(C(=O)OC(C)(C)C)*", 292.15, 50422.0,
        "RSC Polym.Chem. 2026 Fig.7",
    ),
    FoxFlory(
        "poly(vinyl acetate) (PVAc)", "*CC(OC(C)=O)*", 303.15, 3.7e5,
        "Fox & Flory 1948 (secondary)", "low",
    ),
    FoxFlory(
        "poly(L-lactide) (PLLA)", "*OC(C)C(=O)*", 331.15, 5.6e5,
        "Gualandi 2010 (secondary)", "low",
    ),
]


def build_physics_samples(periodic: bool = True) -> List[Sample]:
    out: List[Sample] = []
    for p in POLYMERS:
        g = from_smiles(p.smiles, periodic=periodic)
        for n in N_GRID:
            out.append(
                Sample(graph=g, n=n, targets={"tg": float(p.tg(n))}, params={"physics": 1.0})
            )
    return out


def inspect(predict_fn) -> Dict[str, Dict[str, float]]:
    """Sweep n for each polymer, refit Fox-Flory, and check whether the slope was learned."""
    res = {}
    print(f"{'polymer':36s} {'Tg_inf_pred':>12s} {'Tg_inf_true':>12s} {'K_pred':>10s} {'K_true':>9s}")
    for p in POLYMERS:
        g = from_smiles(p.smiles, periodic=True)
        ns = np.array(N_GRID, dtype=float)
        pred = np.array(
            [predict_fn(Sample(graph=g, n=int(n), targets={"tg": 0.0}, params={})) for n in ns]
        )
        inv_m = 1.0 / (ns * p.m0())
        A = np.stack([np.ones_like(inv_m), inv_m], axis=1)
        coef, *_ = np.linalg.lstsq(A, pred, rcond=None)
        tg_inf, neg_k = float(coef[0]), float(-coef[1])
        r2 = 1 - float(np.sum((pred - A @ coef) ** 2)) / max(
            float(np.sum((pred - pred.mean()) ** 2)), 1e-9
        )
        res[p.name] = {
            "tg_inf_pred": tg_inf,
            "tg_inf_true": p.tg_inf_k,
            "k_pred": neg_k,
            "k_true": p.k_const,
            "r2": r2,
        }
        print(f"{p.name:36s} {tg_inf:12.1f} {p.tg_inf_k:12.1f} {neg_k:10.0f} {p.k_const:9.0f}  R2={r2:.3f}")
    return res
