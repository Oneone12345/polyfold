"""Fox–Flory 物理先验注入。

背景：公开 Tg 数据集全都没有分子量（见设计文档 §11），所以真实训练数据里
n 永远是缺失的。但 Fox–Flory 的常数 K 和 Tg∞ 是有文献值的——用它生成
「同一结构、不同聚合度」的曲线，作为软约束教模型学会 n 依赖，
这不等于伪造实验点：曲线来自已发表的拟合参数，不是拍脑袋的公式。

关键区别（对比 v0.1 的合成数据）：
- v0.1 的标签是任意编的公式，模型学的是公式本身；
- 这里是文献参数的物理定律，只作为辅助正则，真实标签仍然占主导。

文献值（RSC Polym. Chem. 2026 教育综述，Fig.7 拟合参数）：
  poly(Sty)  Tg∞ = 102 °C, K = 72,790
  poly(MMA)  Tg∞ = 124 °C, K = 117,942
  poly(tBA)  Tg∞ = 19 °C,  K = 50,422
低置信补充（不同来源，仅作弱正则）：
  PVAc  Tg∞ ≈ 30 °C,  K ≈ 3.7e5
  PLLA  Tg∞ ≈ 58 °C,  K ≈ 5.6e5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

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
    k_const: float  # K·g/mol，Tg = Tg∞ − K/Mn
    source: str
    confidence: str = "high"

    def m0(self) -> float:
        """重复单元摩尔质量：把两个 `*` 端口换成 H 后，再扣掉这两个 H。

        直接拿「加氢后的质量」当重复单元会多算 2 个氢（那是单体质量，不是单元质量），
        聚乙烯会从 28.05 变成 30.07。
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
    FoxFlory("聚苯乙烯 PS", "*CC(c1ccccc1)*", 375.15, 72790.0, "RSC Polym.Chem. 2026 Fig.7"),
    FoxFlory("聚甲基丙烯酸甲酯 PMMA", "*CC(C)(C(=O)OC)*", 397.15, 117942.0, "RSC Polym.Chem. 2026 Fig.7"),
    FoxFlory("聚丙烯酸叔丁酯 PtBA", "*CC(C)(C(=O)OC(C)(C)C)*", 292.15, 50422.0, "RSC Polym.Chem. 2026 Fig.7"),
    FoxFlory("聚乙酸乙烯酯 PVAc", "*CC(OC(C)=O)*", 303.15, 3.7e5, "Fox & Flory 1948（二手）", "low"),
    FoxFlory("聚乳酸 PLLA", "*OC(C)C(=O)*", 331.15, 5.6e5, "Gualandi 2010（二手）", "low"),
]


def build_physics_samples(periodic: bool = True) -> List[Sample]:
    out: List[Sample] = []
    for p in POLYMERS:
        g = from_smiles(p.smiles, periodic=periodic)
        for n in N_GRID:
            out.append(Sample(graph=g, n=n, targets={"tg": float(p.tg(n))}, params={"physics": 1.0}))
    return out


def inspect( predict_fn, ) -> Dict[str, Dict[str, float]]:
    """对每个聚合物扫 n，反拟合 Fox–Flory，看模型是否学到了正确斜率。"""
    res = {}
    print(f"{'聚合物':30s} {'Tg∞预测':>9s} {'Tg∞真值':>9s} {'K预测':>10s} {'K真值':>9s}")
    for p in POLYMERS:
        g = from_smiles(p.smiles, periodic=True)
        ns = np.array(N_GRID, dtype=float)
        pred = np.array([predict_fn(Sample(graph=g, n=int(n), targets={"tg": 0.0}, params={})) for n in ns])
        inv_m = 1.0 / (ns * p.m0())
        A = np.stack([np.ones_like(inv_m), inv_m], axis=1)
        coef, *_ = np.linalg.lstsq(A, pred, rcond=None)
        tg_inf, neg_k = float(coef[0]), float(-coef[1])
        r2 = 1 - float(np.sum((pred - A @ coef) ** 2)) / max(float(np.sum((pred - pred.mean()) ** 2)), 1e-9)
        res[p.name] = {"tg_inf_pred": tg_inf, "tg_inf_true": p.tg_inf_k,
                       "k_pred": neg_k, "k_true": p.k_const, "r2": r2}
        print(f"{p.name:30s} {tg_inf:9.1f} {p.tg_inf_true if False else p.tg_inf_k:9.1f} {neg_k:10.0f} {p.k_const:9.0f}  R²={r2:.3f}")
    return res
