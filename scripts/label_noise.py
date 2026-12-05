"""How much of the Tg label is noise from near-duplicate records?

The source table is a literature compilation: the same polymer appears several times, once per
measurement or once per source, sometimes with a different reported Tg. This script groups rows by
H-capped InChIKey skeleton (the same trick the PolymerBenchmark2026 curation uses), reports how many
clusters contain more than one row, and how far apart the labels inside a cluster sit.

The output is an upper bound on label noise, not a measurement of it: two rows sharing a skeleton can
legitimately differ in chain length, and the table does not record molecular weight (result 5), so the
within-cluster spread mixes real M-dependence with measurement disagreement. Reported as such.

    python -m scripts.label_noise
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SRC = "data/raw/polybench_Tg.csv"
OUT = "reports/label_noise.json"


def skeleton(smiles: str) -> str:
    """H-capped InChIKey skeleton, falling back to canonical SMILES if InChI is unavailable.

    The repeat unit carries two dummy atoms (`[*]`), which InChI refuses; capping them with hydrogen
    first is what makes two records of the same polymer comparable across sources.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    em = Chem.RWMol(mol)
    for atom in em.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(1)
            atom.SetNoImplicit(False)
    try:
        mol = em.GetMol()
        Chem.SanitizeMol(mol)
        mol = Chem.AddHs(mol)
    except Exception:
        return ""
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:
        key = ""
    if key:
        return key.split("-")[0]
    return "SMILES:" + Chem.MolToSmiles(Chem.RemoveHs(mol))


def main() -> None:
    rows = list(csv.DictReader(Path(SRC).open(encoding="utf-8")))
    groups: dict[str, list[float]] = defaultdict(list)
    bad = 0
    for r in rows:
        k = skeleton(r["smiles"])
        if not k:
            bad += 1
            continue
        groups[k].append(float(r["Tg_K"]))

    multi = {k: v for k, v in groups.items() if len(v) > 1}
    spreads = [max(v) - min(v) for v in multi.values()]
    dup_rows = sum(len(v) for v in multi.values())

    payload = {
        "source": SRC,
        "rows": len(rows),
        "unparsed": bad,
        "unique_skeletons": len(groups),
        "skeletons_with_more_than_one_row": len(multi),
        "rows_in_those_clusters": dup_rows,
        "spread_K": {
            "median": float(statistics.median(spreads)) if spreads else 0.0,
            "mean": float(statistics.fmean(spreads)) if spreads else 0.0,
            "p90": float(sorted(spreads)[int(0.9 * (len(spreads) - 1))]) if spreads else 0.0,
            "max": float(max(spreads)) if spreads else 0.0,
        },
        "share_of_rows_in_multi_row_clusters": round(dup_rows / max(1, len(rows)), 4),
        "interpretation": (
            "Within-cluster spread is an upper bound on label noise: the table carries no molecular "
            "weight, so part of the spread is real chain-length dependence (Fox-Flory). It is quoted "
            "as a bound, never as a noise estimate."
        ),
    }
    Path(OUT).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
