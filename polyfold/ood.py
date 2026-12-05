"""OOD 诊断：误差是否随「与训练集的化学距离」上升。

如果成立，就可以用相似度给区间做分档放大——这是不依赖测试集标签、
唯一诚实的 OOD 校准路径。
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity

from .predict import load
from .realdata import clean, load_tg, scaffold_split, to_samples
from .train_real import predict

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def calibrate_by_similarity() -> None:
    """在验证集上按「与训练集的相似度」分档拟合 q，再拿去测测试集。

    这是唯一不碰测试标签的 OOD 校准路径：验证集和测试集都相对训练集算相似度，
    分档规则一致，所以在验证集上估出的放大系数可以直接迁移。
    """
    model, stats, _ = load("checkpoints/model_real.pt")
    data, _ = clean(load_tg("data/raw/polybench_Tg.csv"))
    train, val, test, _ = scaffold_split(data)

    fp_tr = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s, _ in train]

    def prep(items):
        smis = [s for s, _ in items]
        fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]
        samples = to_samples(items)
        mu, sig = predict(model, samples, stats["tg"])
        y = np.array([s.targets["tg"] for s in samples])
        sims = np.array([max(BulkTanimotoSimilarity(f, fp_tr)) for f in fps])
        return y, mu, np.maximum(sig, 1e-6), sims

    yv, muv, sv, simv = prep(val)
    yt, mut, st, simt = prep(test)

    edges = [0.0, 0.5, 0.65, 0.75, 1.01]
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (simv >= lo) & (simv < hi)
        r = np.abs(yv[m] - muv[m]) / sv[m]
        table.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                      "q68": float(np.quantile(r, 0.68)), "q95": float(np.quantile(r, 0.95))})

    def apply(sims):
        q68 = np.full_like(sims, table[-1]["q68"])
        q95 = np.full_like(sims, table[-1]["q95"])
        for b in table:
            m = (sims >= b["lo"]) & (sims < b["hi"])
            q68[m], q95[m] = b["q68"], b["q95"]
        return q68, q95

    q68, q95 = apply(simt)
    e = np.abs(yt - mut)
    cov68, cov95 = float(np.mean(e <= q68 * st)), float(np.mean(e <= q95 * st))
    w68, w95 = float(np.mean(q68 * st)), float(np.mean(q95 * st))

    print("\n=== 相似度分档校准（验证集拟合 → 测试集评估）===")
    for b in table:
        print(f"  Tanimoto {b['lo']:.2f}-{b['hi']:.2f}  n={b['n']:4d}  q68={b['q68']:.2f}  q95={b['q95']:.2f}")
    print(f"\n  测试集 68% 覆盖 {cov68*100:.1f}%（名义 68）   区间宽度 {w68:.1f} K")
    print(f"  测试集 95% 覆盖 {cov95*100:.1f}%（名义 95）   区间宽度 {w95:.1f} K")

    with open("reports/ood_calibration.json", "w", encoding="utf-8") as f:
        json.dump({"bins": table, "test": {"cov68": cov68, "cov95": cov95,
                                           "width68": w68, "width95": w95}}, f, ensure_ascii=False, indent=2)
    print("\n已写入 reports/ood_calibration.json")


def main() -> None:
    model, stats, _ = load("checkpoints/model_real.pt")
    data, _ = clean(load_tg("data/raw/polybench_Tg.csv"))
    train, _val, test, _info = scaffold_split(data)

    fp_tr = []
    for smi, _ in train:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp_tr.append(GEN.GetFingerprint(mol))

    te = to_samples(test)
    fp_te = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s, _ in test]
    y = np.array([s.targets["tg"] for s in te])
    mu, sig = predict(model, te, stats["tg"])
    err = np.abs(mu - y)
    sims = np.array([max(BulkTanimotoSimilarity(f, fp_tr)) for f in fp_te])

    edges = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
    rows: List[Dict] = []
    print(f"测试集 {len(te)} 条，训练集 {len(fp_tr)} 条指纹")
    print("相似度分档 → 误差")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sims >= lo) & (sims < hi)
        if m.sum() >= 10:
            rows.append({"sim": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                         "mae": float(err[m].mean()), "cov68": float(np.mean(err[m] <= 1.21 * sig[m]))})
            print(f"  Tanimoto {lo:.1f}-{hi:.1f}  n={m.sum():4d}  MAE={err[m].mean():6.1f} K  68%覆盖={rows[-1]['cov68']*100:5.1f}%")

    r = float(np.corrcoef(sims, err)[0, 1])
    med = float(np.median(sims))
    hi_mask = sims >= med
    print(f"\n相似度与绝对误差 r = {r:.3f}")
    print(f"高相似半区 MAE {err[hi_mask].mean():.1f} K   低相似半区 MAE {err[~hi_mask].mean():.1f} K")

    with open("reports/ood_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"bins": rows, "corr": r,
                   "mae_high_sim": float(err[hi_mask].mean()),
                   "mae_low_sim": float(err[~hi_mask].mean()),
                   "sim_median": med, "n_test": len(te)}, f, ensure_ascii=False, indent=2)
    print("\n已写入 reports/ood_analysis.json")


if __name__ == "__main__":
    import sys

    if "--calibrate" in sys.argv:
        calibrate_by_similarity()
    else:
        main()
