"""Classical ML baselines on the same scaffold split: Morgan fingerprints + tree models.

Its only reason to exist is to answer "does the GNN actually beat a 500-line
fingerprint model?". Every polymer ML project has to answer that before release,
or the first reviewer question is exactly this.

Note on the GNN number: it is **read from the training run's report file**, never
hard-coded here. If the report is missing, the comparison is skipped rather than
invented.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from .realdata import DEFAULT_SPLIT_ORDER, clean, load_tg, scaffold_split

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(items: List[Tuple[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for smi, tg in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = np.array(GEN.GetFingerprint(mol), dtype=np.float32)
        desc = np.array(
            [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.NumAromaticRings(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.FractionCSP3(mol),
                mol.GetRingInfo().NumRings(),
                float(mol.GetNumHeavyAtoms()),
            ],
            dtype=np.float32,
        )
        X.append(np.concatenate([fp, desc]))
        y.append(tg)
    return np.stack(X), np.array(y, dtype=np.float32)


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    r2 = 1 - float(np.sum((p - y) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-9)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def read_gnn_mae(path: str) -> Optional[float]:
    """Read the GNN test MAE from a training report. Returns None if unavailable."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return float(payload["test"]["mae"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Classical baselines on the polymer Tg split.")
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument(
        "--gnn-report",
        type=str,
        default="reports/real_metrics_v05.json",
        help="the headline model's report; pass another file to compare against a different run",
    )
    ap.add_argument(
        "--split", type=str, default=DEFAULT_SPLIT_ORDER, choices=["legacy", "random"]
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=(1 if os.name == "nt" else -1),
        help="threads for the random forest and xgboost; 1 avoids joblib IPC failures in sandboxes",
    )
    ap.add_argument("--out", type=str, default="reports/baseline_classic.json")
    args = ap.parse_args()

    data, _ = clean(load_tg(args.data))
    tr, va, te, split_info = scaffold_split(data, seed=args.seed, order=args.split)
    Xtr, ytr = featurize(tr)
    Xte, yte = featurize(te)
    print(f"features: {Xtr.shape[1]}-d (2048-bit Morgan + 10 descriptors)")
    print(f"train {len(ytr)} / test {len(yte)}, zero scaffold overlap, split={args.split}\n")

    base_mae = float(np.mean(np.abs(yte - np.median(ytr))))
    print(f"{'model':26s} {'MAE':>8s} {'RMSE':>8s} {'R2':>8s}")
    print(f"{'training median':26s} {base_mae:8.2f} {'-':>8s} {'-':>8s}")

    results: Dict[str, Dict[str, float]] = {}
    models = {
        "Ridge regression": Ridge(alpha=10.0),
        "Random forest (500 trees)": RandomForestRegressor(
            n_estimators=500, n_jobs=args.n_jobs, random_state=0
        ),
        "XGBoost": XGBRegressor(
            n_estimators=800,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            n_jobs=args.n_jobs,
            random_state=0,
            verbosity=0,
        ),
    }
    for name, m in models.items():
        m.fit(Xtr, ytr)
        r = metrics(yte, m.predict(Xte))
        results[name] = r
        print(f"{name:26s} {r['mae']:8.2f} {r['rmse']:8.2f} {r['r2']:8.4f}")

    best_name, best = min(results.items(), key=lambda kv: kv[1]["mae"])

    gnn = read_gnn_mae(args.gnn_report)
    gap = None
    if gnn is None:
        print(
            f"\nGNN MAE unavailable: {args.gnn_report} not found or malformed.\n"
            f"Run `python -m polyfold.train_real --report {args.gnn_report}` first."
        )
        print(f"strongest baseline: {best_name}  {best['mae']:.2f} K")
    else:
        gap = (gnn - best["mae"]) / best["mae"] * 100
        print(f"\nPolyFold GNN ({args.gnn_report})  {gnn:8.2f}")
        print(f"strongest baseline: {best_name}  {best['mae']:.2f} K")
        print(f"GNN vs strongest baseline: {gap:+.1f}%")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_median_mae": base_mae,
                "models": results,
                "gnn_mae": gnn,
                "gnn_report": args.gnn_report if gnn is not None else None,
                "gnn_vs_best_pct": gap,
                "best_baseline": best_name,
                "split": {"order": args.split, **split_info},
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
