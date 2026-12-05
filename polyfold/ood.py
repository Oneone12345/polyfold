"""Out-of-distribution diagnostics: does the error grow with chemical distance?

If it does, similarity can be used to widen intervals by tier - the only honest
OOD calibration path, because it never touches test labels.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity

from .predict import load
from .realdata import DEFAULT_SPLIT_ORDER, clean, load_tg, scaffold_split, to_samples
from .train_real import predict

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fingerprints(items) -> List:
    return [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s, _ in items]


def similarity_calibration(
    model, stats, train, val, test
) -> Dict:
    """Fit per-similarity-tier conformal scales on val, evaluate on test.

    Rules are identical for val and test (both measured against the training set),
    so the inflation factors estimated on val transfer without touching test labels.
    """
    fp_tr = _fingerprints(train)

    def prep(items):
        smis = [s for s, _ in items]
        fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]
        samples = to_samples(items)
        mu, sig = predict(model, samples, stats)
        y = np.array([s.targets["tg"] for s in samples])
        sims = np.array([max(BulkTanimotoSimilarity(f, fp_tr)) for f in fps])
        return y, mu, np.maximum(sig, 1e-6), sims

    yv, muv, sv, simv = prep(val)
    yt, mut, st, simt = prep(test)

    edges = [0.0, 0.5, 0.65, 0.75, 1.01]
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (simv >= lo) & (simv < hi)
        if m.sum() == 0:
            continue
        r = np.abs(yv[m] - muv[m]) / sv[m]
        table.append(
            {
                "lo": lo,
                "hi": hi,
                "n": int(m.sum()),
                "q68": float(np.quantile(r, 0.68)),
                "q95": float(np.quantile(r, 0.95)),
            }
        )
    if not table:
        return {"bins": [], "test": None}

    def apply(sims):
        q68 = np.full_like(sims, table[-1]["q68"])
        q95 = np.full_like(sims, table[-1]["q95"])
        for b in table:
            m = (sims >= b["lo"]) & (sims < b["hi"])
            q68[m], q95[m] = b["q68"], b["q95"]
        return q68, q95

    q68, q95 = apply(simt)
    e = np.abs(yt - mut)
    return {
        "bins": table,
        "test": {
            "cov68": float(np.mean(e <= q68 * st)),
            "cov95": float(np.mean(e <= q95 * st)),
            "width68": float(np.mean(q68 * st)),
            "width95": float(np.mean(q95 * st)),
        },
    }


def read_q68(model_path: str) -> Optional[float]:
    """Conformal q68 written next to the checkpoint by train_real.py.

    Returns None rather than inventing a constant: the previous version used a
    hard-coded 1.21, which silently mis-stated coverage for every other model.
    """
    stem = os.path.basename(model_path).replace(".pt", ".json")
    if stem.startswith("model"):
        stem = "calibration" + stem[len("model") :]
    cand = os.path.join(os.path.dirname(model_path) or ".", stem)
    if not os.path.exists(cand):
        return None
    try:
        with open(cand, encoding="utf-8") as f:
            return float(json.load(f)["tg"]["q68"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Similarity-tier OOD diagnostics.")
    ap.add_argument(
        "--model",
        type=str,
        default="checkpoints/model_v04.pt",
        help="default is the headline (v0.4) checkpoint",
    )
    ap.add_argument("--data", type=str, default="data/raw/polybench_Tg.csv")
    ap.add_argument(
        "--split", type=str, default=DEFAULT_SPLIT_ORDER, choices=["legacy", "random"]
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true", help="fit similarity-tier scales and evaluate")
    args = ap.parse_args()

    model, stats, _ = load(args.model)
    data, _ = clean(load_tg(args.data))
    train, val, test, _info = scaffold_split(data, seed=args.seed, order=args.split)

    if args.calibrate:
        res = similarity_calibration(model, stats["tg"], train, val, test)
        print("\n=== similarity-tier calibration (fit on val -> evaluate on test) ===")
        for b in res["bins"]:
            print(
                f"  Tanimoto {b['lo']:.2f}-{b['hi']:.2f}  n={b['n']:4d}  "
                f"q68={b['q68']:.2f}  q95={b['q95']:.2f}"
            )
        t = res["test"]
        print(
            f"\n  test 68% coverage {t['cov68']*100:.1f}% (nominal 68)   width {t['width68']:.1f} K"
        )
        print(
            f"  test 95% coverage {t['cov95']*100:.1f}% (nominal 95)   width {t['width95']:.1f} K"
        )
        with open("reports/ood_calibration.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("\nwritten to reports/ood_calibration.json")
        return

    fp_tr = _fingerprints(train)
    te = to_samples(test)
    fp_te = _fingerprints(test)
    y = np.array([s.targets["tg"] for s in te])
    mu, sig = predict(model, te, stats["tg"])
    err = np.abs(mu - y)
    sims = np.array([max(BulkTanimotoSimilarity(f, fp_tr)) for f in fp_te])

    edges = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
    rows: List[Dict] = []
    q68 = read_q68(args.model)
    print(f"test set {len(te)} rows, {len(fp_tr)} training fingerprints")
    if q68 is None:
        print("no calibration file found next to the checkpoint: the cov68 column is omitted")
    else:
        print(f"conformal q68 = {q68:.3f} (read from the checkpoint's calibration file)")
    print("similarity tier -> error")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sims >= lo) & (sims < hi)
        if m.sum() >= 10:
            row = {
                "sim": f"{lo:.1f}-{hi:.1f}",
                "n": int(m.sum()),
                "mae": float(err[m].mean()),
                "cov68": float(np.mean(err[m] <= q68 * sig[m])) if q68 is not None else None,
            }
            rows.append(row)
            cov_txt = "n/a" if row["cov68"] is None else f"{row['cov68']*100:5.1f}%"
            print(
                f"  Tanimoto {lo:.1f}-{hi:.1f}  n={m.sum():4d}  MAE={err[m].mean():6.1f} K  "
                f"68% coverage={cov_txt}"
            )

    r = float(np.corrcoef(sims, err)[0, 1])
    med = float(np.median(sims))
    hi_mask = sims >= med
    print(f"\nsimilarity vs absolute error r = {r:.3f}")
    print(
        f"high-similarity half MAE {err[hi_mask].mean():.1f} K   "
        f"low-similarity half MAE {err[~hi_mask].mean():.1f} K"
    )

    with open("reports/ood_analysis.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "bins": rows,
                "corr": r,
                "mae_high_sim": float(err[hi_mask].mean()),
                "mae_low_sim": float(err[~hi_mask].mean()),
                "sim_median": med,
                "n_test": len(te),
                "model": args.model,
                "q68": q68,
                "split": args.split,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\nwritten to reports/ood_analysis.json")


if __name__ == "__main__":
    main()
