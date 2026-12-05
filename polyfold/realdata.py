"""真实数据层：PolyBench26 / PolyMetriX 实验 Tg 的加载、清洗与骸架划分。

设计要点：
1. 清洗每一步都计数并报告，不静默丢数据。
2. 用 Bemis–Murcko 骸架做分组划分，避免同系物同时落进训练和测试。
3. 统计「同结构重复测量的标准差」——这是模型误差的物理下限。
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit import RDLogger

from .chem import from_smiles
from .data import Sample

RDLogger.DisableLog("rdApp.*")

TG_MIN_K, TG_MAX_K = 100.0, 900.0


@dataclass
class CleanStats:
    total: int = 0
    unparsable: int = 0
    wrong_ports: int = 0
    bad_value: int = 0
    duplicates: int = 0
    kept: int = 0
    unique_structures: int = 0
    repeat_groups: int = 0
    repeat_median_std_k: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return self.__dict__.copy()


def _canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_dummy = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
    if n_dummy != 2:
        return "wrong_ports"
    return Chem.MolToSmiles(mol)


def load_tg(path: str) -> List[Tuple[str, float]]:
    rows: List[Tuple[str, float]] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for r in reader:
            smi = (r.get("smiles") or "").strip()
            val = (r.get("Tg_K") or "").strip()
            if not smi:
                continue
            try:
                tg = float(val)
            except ValueError:
                tg = float("nan")
            rows.append((smi, tg))
    return rows


def clean(rows: Sequence[Tuple[str, float]]) -> Tuple[List[Tuple[str, float]], CleanStats]:
    stats = CleanStats(total=len(rows))
    by_canon: Dict[str, List[float]] = {}
    for smi, tg in rows:
        canon = _canonical(smi)
        if canon is None:
            stats.unparsable += 1
            continue
        if canon == "wrong_ports":
            stats.wrong_ports += 1
            continue
        if not np.isfinite(tg) or not (TG_MIN_K <= tg <= TG_MAX_K):
            stats.bad_value += 1
            continue
        by_canon.setdefault(canon, []).append(tg)

    stats.unique_structures = len(by_canon)
    stats.duplicates = sum(len(v) - 1 for v in by_canon.values())

    spreads = [float(np.std(v)) for v in by_canon.values() if len(v) >= 2]
    stats.repeat_groups = len(spreads)
    stats.repeat_median_std_k = float(np.median(spreads)) if spreads else 0.0

    data = [(c, float(np.median(v))) for c, v in by_canon.items()]
    stats.kept = len(data)
    return data, stats


def murcko_key(smiles: str) -> str:
    """Bemis–Murcko 骸架作为分组键；无环结构归入同一个 acyclic 组。"""
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "unparsable"
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else "acyclic"
    except Exception:
        # 兜底：元素组成 + 环数
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "unparsable"
        counts = sorted(re.findall(r"\[?([A-Z][a-z]?)\]?", Chem.MolToSmiles(mol)))
        return f"{''.join(counts)}_{mol.GetRingInfo().NumRings()}"


def scaffold_split(
    data: Sequence[Tuple[str, float]], fracs: Tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0
) -> Tuple[List, List, List, Dict]:
    groups: Dict[str, List[Tuple[str, float]]] = {}
    for smi, tg in data:
        groups.setdefault(murcko_key(smi), []).append((smi, tg))
    keys = sorted(groups, key=lambda k: len(groups[k]), reverse=True)
    n_total = len(data)
    targets = [fracs[0] * n_total, fracs[1] * n_total]
    train, val, test = [], [], []
    for k in keys:
        g = groups[k]
        if len(train) < fracs[0] * n_total:
            train.extend(g)
        elif len(val) < fracs[1] * n_total:
            val.extend(g)
        else:
            test.extend(g)
    info = {
        "scaffolds": len(groups),
        "largest_group": max(len(v) for v in groups.values()),
        "train_scaffolds": len({murcko_key(s) for s, _ in train}),
        "test_scaffolds": len({murcko_key(s) for s, _ in test}),
        "test_seen_in_train": len({murcko_key(s) for s, _ in test} & {murcko_key(s) for s, _ in train}),
    }
    return train, val, test, info


def to_samples(data: Sequence[Tuple[str, float]], periodic: bool = True) -> List[Sample]:
    out: List[Sample] = []
    for smi, tg in data:
        try:
            g = from_smiles(smi, periodic=periodic)
        except Exception:
            continue
        out.append(Sample(graph=g, n=None, targets={"tg": float(tg)}, params={}))
    return out


def build_real_dataset(path: str, out_dir: str = "reports", periodic: bool = True) -> Dict:
    rows = load_tg(path)
    data, stats = clean(rows)
    train, val, test, split_info = scaffold_split(data)
    report = {
        "source": os.path.basename(path),
        "clean": stats.as_dict(),
        "split": {"n_train": len(train), "n_val": len(val), "n_test": len(test), **split_info},
        "tg_range_K": [float(min(v for _, v in data)), float(max(v for _, v in data))],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "real_dataset_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"train": to_samples(train, periodic), "val": to_samples(val, periodic), "test": to_samples(test, periodic), "report": report}


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/polybench_Tg.csv"
    ds = build_real_dataset(path)
    print(json.dumps(ds["report"], ensure_ascii=False, indent=2))
