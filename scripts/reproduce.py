"""One-command reproduction: download data -> train -> baselines -> summary.

Usage:
    python -m scripts.reproduce               # full pipeline (pretrain + physics, ~25 min CPU)
    python -m scripts.reproduce --fast        # skip pretraining and the physics prior (~8 min)
    python -m scripts.reproduce --split random   # corrected split protocol (numbers will differ)

Downloads are verified against the SHA-256 of the copies used for the reported
numbers. A mismatch is reported loudly rather than silently accepted.

Outputs are written to `checkpoints/model_reproduced.pt` and `reports/*_reproduced.json`:
a re-run never overwrites an archived artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

RAW = "data/raw"
MIRROR = "https://ghfast.top/https://raw.githubusercontent.com"

# (url, sha256 of the copy used for the archived results, required?)
FILES = {
    "polybench_Tg.csv": (
        f"{MIRROR}/rlearsch/PolymerBenchmark2026/main/data/polybench_Tg.csv",
        "b6d2b9f83419c94c5b24200b0288d9a7b53256931d87ffc1533c8884119a09d3",
        True,
    ),
    "polybench_chemprop.csv": (
        f"{MIRROR}/rlearsch/PolymerBenchmark2026/main/data/polybench_chemprop.csv",
        "6f9d4d8c0cb8154a2150235569ba71f116f9bda1417303e19184e46d64a8bc46",
        False,
    ),
    "PI1M_v2.csv": (
        f"{MIRROR}/RUIMINMA1996/PI1M/master/PI1M_v2.csv",
        "8b8d3ce5720d43a3c241385083aa34acfb8bf009b314cd4dc588f2d00ce9e77e",
        False,
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: str, expected: str, required: bool) -> bool:
    got = sha256(path)
    if got == expected:
        print(f"  checksum OK: {os.path.basename(path)}")
        return True
    print(
        f"  CHECKSUM MISMATCH: {os.path.basename(path)}\n"
        f"    expected {expected}\n    got      {got}"
    )
    if required:
        raise SystemExit("Refusing to continue with an unverified primary dataset.")
    print("  continuing (optional file)")
    return False


def ensure_data(need_pi1m: bool, check: bool) -> None:
    os.makedirs(RAW, exist_ok=True)
    for name, (url, digest, required) in FILES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and os.path.getsize(path) > 1024:
            print(f"  exists, skipping download: {name}")
            if check:
                verify(path, digest, required)
            continue
        if name == "PI1M_v2.csv" and not need_pi1m:
            print("  skipping PI1M (--fast)")
            continue
        print(f"  downloading {name} ...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"  failed: {e}\n  Download it manually and place it at {path}")
            if required:
                raise SystemExit("Primary dataset missing; cannot continue.")
            continue
        if check:
            verify(path, digest, required)


def run_module(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print("  $ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip pretraining and the physics prior")
    ap.add_argument(
        "--split",
        default="legacy",
        choices=["legacy", "random"],
        help="legacy reproduces the archived numbers; random is the recommended protocol",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-checksum", action="store_true", help="skip SHA-256 verification")
    args = ap.parse_args()
    check = not args.no_checksum

    print("[1/4] data")
    ensure_data(need_pi1m=not args.fast, check=check)

    if not args.fast:
        print("[2/4] self-supervised pretraining")
        run_module(
            "polyfold.pretrain", "--rows", "15000", "--epochs", "4", "--out", "checkpoints/pretrained.pt"
        )
        print("[3/4] downstream training (pretrained init + physics prior)")
        run_module(
            "polyfold.train_real",
            "--epochs", "60",
            "--init", "checkpoints/pretrained.pt",
            "--physics", "0.3",
            "--physics-mode", "step",
            "--out", "checkpoints/model_reproduced.pt",
            "--report", "reports/real_metrics_reproduced.json",
            "--split", args.split,
            "--seed", str(args.seed),
        )
    else:
        print("[2/4] skipping pretraining")
        print("[3/4] downstream training (from scratch, no physics prior)")
        run_module(
            "polyfold.train_real",
            "--epochs", "60",
            "--out", "checkpoints/model_reproduced.pt",
            "--report", "reports/real_metrics_reproduced.json",
            "--split", args.split,
            "--seed", str(args.seed),
        )

    print("[4/4] classical baselines")
    run_module(
        "polyfold.baseline",
        "--gnn-report", "reports/real_metrics_reproduced.json",
        "--out", "reports/baseline_reproduced.json",
        "--split", args.split,
        "--seed", str(args.seed),
    )

    print("\n=== summary (reproduced run; archived artifacts are untouched) ===")
    with open("reports/real_metrics_reproduced.json", encoding="utf-8") as f:
        gnn = json.load(f)["test"]["mae"]
    with open("reports/baseline_reproduced.json", encoding="utf-8") as f:
        base = json.load(f)
    print(f"PolyFold GNN : {gnn:.2f} K")
    for k, v in base["models"].items():
        print(f"{k:26s}: {v['mae']:.2f} K")
    print(f"training-median baseline: {base['baseline_median_mae']:.2f} K")
    if base.get("gnn_vs_best_pct") is not None:
        print(f"GNN vs strongest baseline: {base['gnn_vs_best_pct']:+.1f}%")
    print(f"split={args.split}  seed={args.seed}")


if __name__ == "__main__":
    main()
