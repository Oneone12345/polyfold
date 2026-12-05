"""Re-derive every archived metric from the checkpoint and compare with the JSON.

Why this exists: on 2026-12-05 the archived JSONs had their non-ASCII keys
rewritten in English. Editing an archival artifact - even cosmetically - breaks
the "this file is the raw output of that run" contract, and no reader can check
it. This script restores the missing half of the contract: it recomputes the
numbers from the checkpoints and fails loudly if any of them moved.

Usage:
    python -m scripts.verify_artifacts
Exit code 0 = every field matches, 1 = at least one mismatch, 2 = incomplete
(some checkpoint absent, or nothing verified). Pass --allow-partial to accept a
deliberately reduced checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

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

# Runs on the recommended (random) scaffold ordering. From v0.10 each draw has its
# own checkpoint, so every row of the headline table is re-derivable, not just quoted.
PAIRS_DRAWS: List[Tuple[str, str, str, int]] = [
    (f"checkpoints/model_draw{d}.pt", f"reports/draw{d}.json", f"checkpoints/calibration_draw{d}.json", d)
    for d in range(10)
]

# Crossed initialisation seeds on the first three draws: separates run-to-run noise
# from draw-to-draw spread.
PAIRS_CROSSED: List[Tuple[str, str, str, int]] = [
    (f"checkpoints/model_draw{d}_init{i}.pt", f"reports/draw{d}_init{i}.json", f"checkpoints/calibration_draw{d}_init{i}.json", d)
    for d in (0, 1, 2)
    for i in (1, 2)
]

# Same corpus as the legacy headline (100k), same recipe, different split: this is
# the single row that isolates protocol from corpus.
PAIRS_CORPUS: List[Tuple[str, str, str, int]] = [
    ("checkpoints/model_draw0_100k.pt", "reports/draw0_100k.json", "checkpoints/calibration_draw0_100k.json", 0),
]

# Seed-replication runs: same legacy split and recipe, different weight initialisation.
# They carry the "seed sd about 1 K" error bar, so they belong to the check.
PAIRS_SEEDS: List[Tuple[str, str, str]] = [
    ("checkpoints/seed1_15k.pt", "reports/seed1_15k.json", ""),
    ("checkpoints/seed2_15k.pt", "reports/seed2_15k.json", ""),
    ("checkpoints/seed1_100k.pt", "reports/seed1_100k.json", ""),
    ("checkpoints/seed2_100k.pt", "reports/seed2_100k.json", ""),
]

TOL = 1e-6
allow_partial = False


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
    # Graphs depend only on the SMILES, and the twelve splits share most rows: building them once
    # turns a 20-minute check into a two-minute one without touching any number.
    graphs: Dict[str, object] = {}

    def samples(rows) -> list:
        from polyfold.chem import from_smiles
        from polyfold.data import Sample

        out = []
        for smi, tg in rows:
            g = graphs.get(smi)
            if g is None:
                g = from_smiles(smi, periodic=True)
                graphs[smi] = g
            out.append(Sample(graph=g, n=None, targets={"tg": float(tg)}, params={}))
        return out

    def splits_for(order: str, split_seed: int):
        key = (order, split_seed)
        if key not in cache:
            tr, _va, te, info = scaffold_split(data, order=order, seed=split_seed)
            cache[key] = (samples(tr), samples(te), info)
        return cache[key]

    failures = 0
    verified = 0
    skipped = []
    runs = (
        [(p + (0,), "legacy", 0) for p in PAIRS]
        + [(p + (0,), "legacy", 0) for p in PAIRS_SEEDS]
        + [(p, "random", p[3]) for p in PAIRS_DRAWS]
        + [(p, "random", p[3]) for p in PAIRS_CROSSED]
        + [(p, "random", p[3]) for p in PAIRS_CORPUS]
    )
    for (ckpt, report_path, calib_path, _split_tag), order, split_seed in runs:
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
    print("random split used (draw 0):", splits_for("random", 0)[2])
    print(f"checkpoints verified: {verified} / {len(runs)}")
    if skipped:
        print("NOT VERIFIED (checkpoint absent): " + ", ".join(skipped))
    print("FAILURES:", failures)
    if verified == 0:
        print("\nRESULT: nothing was verified. A clone that skips every checkpoint cannot pass this")
        print("check: the checkpoints are part of the archive, re-download the release assets.")
        return 2
    if failures:
        return 1
    if skipped:
        print("\nRESULT: partial verification only - not every checkpoint is present, so this run")
        print("cannot report a pass. Re-download the release assets, or pass --allow-partial if a")
        print("deliberately reduced checkout is what you meant to check.")
        return 0 if allow_partial else 2
    print(f"\nRESULT: all {verified} archived checkpoints reproduce their reports.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Re-derive every archived metric from its checkpoint.")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="return 0 even when some checkpoints are absent (default: treat that as incomplete)",
    )
    args = ap.parse_args()
    allow_partial = args.allow_partial
    sys.exit(main())
