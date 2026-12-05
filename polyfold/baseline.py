"""经典机器学习基线：同一个骸架划分，Morgan 指纹 + 树模型。

存在的唯一目的：回答「这个 GNN 到底有没有跑赢一个 500 行的指纹模型」。
任何聚合物 ML 项目在发布前都必须回答这个问题，否则 reviewer 第一句就是它。
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from .realdata import clean, load_tg, scaffold_split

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


def main() -> None:
    data, _ = clean(load_tg("data/raw/polybench_Tg.csv"))
    tr, va, te, _ = scaffold_split(data)
    Xtr, ytr = featurize(tr)
    Xte, yte = featurize(te)
    print(f"特征 {Xtr.shape[1]} 维（2048 位 Morgan + 10 个描述符）")
    print(f"train {len(ytr)} / test {len(yte)}，骸架零重叠\n")

    base_mae = float(np.mean(np.abs(yte - np.median(ytr))))
    print(f"{'模型':22s} {'MAE':>8s} {'RMSE':>8s} {'R2':>8s}")
    print(f"{'训练集中位数':22s} {base_mae:8.2f} {'-':>8s} {'-':>8s}")

    results: Dict[str, Dict[str, float]] = {}
    models = {
        "Ridge 回归": Ridge(alpha=10.0),
        "随机森林 (500 树)": RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=0),
        "XGBoost": XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.6, n_jobs=-1,
                                random_state=0, verbosity=0),
    }
    for name, m in models.items():
        m.fit(Xtr, ytr)
        r = metrics(yte, m.predict(Xte))
        results[name] = r
        print(f"{name:22s} {r['mae']:8.2f} {r['rmse']:8.2f} {r['r2']:8.4f}")

    best = min(results.items(), key=lambda kv: kv[1]["mae"])
    ours = 32.72
    print(f"\nPolyFold v0.4（GNN）      {ours:8.2f}")
    print(f"最强基线: {best[0]}  {best[1]['mae']:.2f} K")
    gap = (ours - best[1]["mae"]) / best[1]["mae"] * 100
    print(f"GNN 相对最强基线：{gap:+.1f}%")

    with open("reports/baseline_classic.json", "w", encoding="utf-8") as f:
        json.dump({"baseline_median_mae": base_mae, "models": results, "gnn_mae": ours,
                   "gnn_vs_best_pct": gap, "n_train": int(len(ytr)), "n_test": int(len(yte))},
                  f, ensure_ascii=False, indent=2)
    print("\n已写入 reports/baseline_classic.json")


if __name__ == "__main__":
    main()
