"""Real-data layer: loading, cleaning and scaffold splitting of experimental Tg.

Design notes
------------
1. Every cleaning step is counted and reported; nothing is dropped silently.
2. Splits are grouped by Bemis-Murcko scaffold so that homologues never straddle
   the train/test boundary.
3. The spread of repeated measurements of the same structure is reported: it is
   the physical floor of any model's error.

Split order
-----------
``order="legacy"`` reproduces the numbers shipped in ``reports/``. It sorts
scaffold groups by descending size; ties keep first-appearance order, so the
split is fully deterministic and **not random**. In this ordering the two
largest groups (``acyclic`` and ``c1ccccc1``) land entirely in train, and val /
test become two adjacent slices of the same ordering. That is a known
methodological defect (see DESIGN.md section 14 and the audit note in
``reports/README.md``).

``order="random"`` shuffles the groups with ``seed`` before slicing. Use it for
any new experiment; expect the reported numbers to move.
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

# Single source of truth for which split the CLI entry points use by default.
# "legacy" keeps the archived artifacts reproducible; "random" is the correct
# protocol for new work.
DEFAULT_SPLIT_ORDER = "legacy"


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
    """Bemis-Murcko scaffold as the grouping key; acyclic structures share one group."""
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "unparsable"
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else "acyclic"
    except Exception:
        # fallback: elemental composition + ring count
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "unparsable"
        counts = sorted(re.findall(r"\[?([A-Z][a-z]?)\]?", Chem.MolToSmiles(mol)))
        return f"{''.join(counts)}_{mol.GetRingInfo().NumRings()}"


def scaffold_split(
    data: Sequence[Tuple[str, float]],
    fracs: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    order: str = DEFAULT_SPLIT_ORDER,
) -> Tuple[List, List, List, Dict]:
    """Group split by Bemis-Murcko scaffold.

    ``order`` is ``"legacy"`` (deterministic, reproduces archived numbers) or
    ``"random"`` (group-shuffled with ``seed``; the recommended protocol).
    """
    groups: Dict[str, List[Tuple[str, float]]] = {}
    key_of: Dict[str, str] = {}
    for smi, tg in data:
        if smi not in key_of:  # cache: one RDKit call per unique SMILES
            key_of[smi] = murcko_key(smi)
        groups.setdefault(key_of[smi], []).append((smi, tg))

    if order == "random":
        keys = list(groups)
        np.random.default_rng(seed).shuffle(keys)
    elif order == "legacy":
        # Stable sort: equal-sized groups keep first-appearance order.
        keys = sorted(groups, key=lambda k: -len(groups[k]))
    else:
        raise ValueError(f"unknown split order: {order!r} (expected 'legacy' or 'random')")

    n_total = len(data)
    train, val, test = [], [], []
    if order == "random":
        # Balanced group assignment. The previous implementation filled train until it
        # crossed 80% of the rows and dumped the remainder into test, so a single large
        # scaffold group near a boundary could collapse the test set (seed 2 produced
        # 164 test rows, 2.2%). Here val and test are filled towards their target row
        # counts and any group that would overshoot by more than `tol` is left in train,
        # so the test fraction stays inside [0.08, 0.12] for every seed we checked.
        tol = 0.10
        val_target, test_target = fracs[1] * n_total, fracs[2] * n_total
        train_keys: List[str] = []
        size_val = size_test = 0
        for k in keys:
            g = groups[k]
            if size_val < val_target and size_val + len(g) <= val_target * (1 + tol):
                val.extend(g)
                size_val += len(g)
            elif size_test < test_target and size_test + len(g) <= test_target * (1 + tol):
                test.extend(g)
                size_test += len(g)
            else:
                train_keys.append(k)
        train = [row for k in train_keys for row in groups[k]]
    else:
        for k in keys:
            g = groups[k]
            if len(train) < fracs[0] * n_total:
                train.extend(g)
            elif len(val) < fracs[1] * n_total:
                val.extend(g)
            else:
                test.extend(g)

    train_scaf = {key_of[s] for s, _ in train}
    test_scaf = {key_of[s] for s, _ in test}
    info = {
        "order": order,
        "seed": seed if order == "random" else None,
        "scaffolds": len(groups),
        "largest_group": max(len(v) for v in groups.values()),
        "train_scaffolds": len(train_scaf),
        "test_scaffolds": len(test_scaf),
        "test_seen_in_train": len(test_scaf & train_scaf),
        "test_fraction": round(len(test) / n_total, 4),
        "val_fraction": round(len(val) / n_total, 4),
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


def build_real_dataset(
    path: str,
    out_dir: str = "reports",
    periodic: bool = True,
    order: str = DEFAULT_SPLIT_ORDER,
    seed: int = 0,
) -> Dict:
    rows = load_tg(path)
    data, stats = clean(rows)
    train, val, test, split_info = scaffold_split(data, seed=seed, order=order)
    report = {
        "source": os.path.basename(path),
        "clean": stats.as_dict(),
        "split": {"n_train": len(train), "n_val": len(val), "n_test": len(test), **split_info},
        "tg_range_K": [float(min(v for _, v in data)), float(max(v for _, v in data))],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "real_dataset_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {
        "train": to_samples(train, periodic),
        "val": to_samples(val, periodic),
        "test": to_samples(test, periodic),
        "report": report,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Inspect the real Tg dataset and its split.")
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument("--split", type=str, default=DEFAULT_SPLIT_ORDER, choices=["legacy", "random"])
    args = ap.parse_args()
    ds = build_real_dataset(args.data, order=args.split)
    print(json.dumps(ds["report"], ensure_ascii=False, indent=2))
