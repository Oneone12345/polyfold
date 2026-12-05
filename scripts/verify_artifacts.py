"""Re-derive every archived metric from the checkpoint and compare with the JSON.

Why this exists: on 2026-12-05 the archived JSONs had their non-ASCII keys
rewritten in English. Editing an archival artifact - even cosmetically - breaks
the "this file is the raw output of that run" contract, and no reader can check
it. This script restores the missing half of the contract: it recomputes the
numbers from the checkpoints and fails loudly if any of them moved.

Usage:
    python -m scripts.verify_artifacts
Exit code 0 = every field matches, 1 = at least one mismatch, 2 = nothing verified.
"""

from __future__ import annotations

import json
import os
import sys
from typing import List, Tuple

import numpy as np

from polyfold.predict import load
from polyfold.realdata import clean, load_tg, scaffold_split, to_samples
from polyfold.train_real import predict

# checkpoint -> (report, calibration sidecar)
PAIRS: List[Tuple[str, str, str]] = [
    ("checkpoints/model_real.pt", "reports/real_metrics.json", "checkpoints/calibration_real.json"),
    ("checkpoints/model_real_pt.pt", "reports/real_metrics_pretrained.json", "checkpoints/calibration_real_pt.json"),
    ("checkpoints/model_real_phys.pt", "reports/real_metrics_physics.json", "checkpoints/calibration_real_phys.json"),
    ("checkpoints/model_v04.pt", "reports/real_metrics_v04.json", "checkpoints/calibration_v04.json"),
    ("checkpoints/model_v05.pt", "reports/real_metrics_v05.json", "checkpoints/calibration_v05.json"),
]

# Runs on the recommended (random) scaffold ordering. Both use split_seed 0, so the
# split is identical and only the initialisation differs.
PAIRS_RANDOM: List[Tuple[str, str, str]] = [
    ("checkpoints/model_random_s0.pt", "reports/real_metrics_random_s0.json", "checkpoints/calibration_random_s0.json"),
    ("checkpoints/model_random_s1.pt", "reports/real_metrics_random_s1.json", "checkpoints/calibration_random_s1.json"),
]

TOL = 1e-6


def close(a: float, b: float) -> bool:
    if b is None:
        return False
    return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))


def check(name: str, got: float, want: float, problems: List[str]) -> None:
    ok = close(got, want)
    print(f"    {name:22s} got {got:14.6f}   archived {want:14.6f}   {'OK' if ok else 'MISMATCH'}")
    if not ok:
        problems.append(f"{name}: got {got}, archived {want}")


def main() -> int:
    data, _ = clean(load_tg("data/raw/polybench_Tg.csv"))
    cache = {}

    def splits_for(order: str, split_seed: int):
        key = (order, split_seed)
        if key not in cache:
            tr, _va, te, info = scaffold_split(data, order=order, seed=split_seed)
            cache[key] = (to_samples(tr), to_samples(te), info)
        return cache[key]

    failures = 0
    verified = 0
    skipped = []
    runs = [(p, "legacy", 0) for p in PAIRS] + [(p, "random", 0) for p in PAIRS_RANDOM]
    for (ckpt, report_path, calib_path), order, split_seed in runs:
        print(f"\n{ckpt}  ->  {report_path}")
        if not os.path.exists(ckpt):
            print("    checkpoint missing, skipped")
            skipped.append(ckpt)
            continue
        verified += 1
        tr_set, test_set, info = splits_for(order, split_seed)
        y = np.array([s.targets["tg"] for s in test_set])
        y_tr = np.array([s.targets["tg"] for s in tr_set])
        rep = json.load(open(report_path, encoding="utf-8"))
        model, stats, _ = load(ckpt)
        mu, sig = predict(model, test_set, stats["tg"])
        err = np.abs(mu - y)
        problems: List[str] = []

        check("test.mae", err.mean(), rep["test"]["mae"], problems)
        check("test.rmse", float(np.sqrt(np.mean((mu - y) ** 2))), rep["test"]["rmse"], problems)
        ss_res = float(np.sum((mu - y) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        check("test.r2", 1 - ss_res / ss_tot, rep["test"]["r2"], problems)
        check(
            "test.baseline_median_mae",
            float(np.mean(np.abs(y - np.median(y_tr)))),
            rep["test"]["baseline_median_mae"],
            problems,
        )
        if os.path.exists(calib_path):
            cal = json.load(open(calib_path, encoding="utf-8"))["tg"]
            check(
                "coverage.68",
                float(np.mean(err <= cal["q68"] * sig)),
                rep["coverage"]["68"],
                problems,
            )
            check(
                "coverage.95",
                float(np.mean(err <= cal["q95"] * sig)),
                rep["coverage"]["95"],
                problems,
            )
        else:
            print("    no calibration sidecar, coverage not checked")
        check("n_params", float(sum(p.numel() for p in model.parameters())), float(rep["n_params"]), problems)

        for lo, hi in [(0, 250), (250, 400), (400, 550), (550, 1000)]:
            key = f"{lo}-{hi}K"
            if key not in rep["per_bin"]:
                continue
            m = (y >= lo) & (y < hi)
            check(f"per_bin.{key}.mae", float(err[m].mean()), rep["per_bin"][key]["mae"], problems)

        if problems:
            failures += 1
            print("    RESULT: MISMATCH")
        else:
            print("    RESULT: all fields reproduced")

    print("\nlegacy split used:", splits_for("legacy", 0)[2])
    print("random split used:", splits_for("random", 0)[2])
    print(f"checkpoints verified: {verified} / {len(runs)}")
    if skipped:
        print("NOT VERIFIED (checkpoint absent): " + ", ".join(skipped))
    print("FAILURES:", failures)
    if verified == 0:
        print("\nRESULT: nothing was verified. A clone that skips every checkpoint cannot pass this")
        print("check: the checkpoints are part of the archive, re-download the release assets.")
        return 2
    if skipped:
        print("\nRESULT: partial verification only; treat FAILURES: 0 as covering the verified subset.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
