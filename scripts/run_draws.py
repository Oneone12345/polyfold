"""Regenerate every row of the split-draw table in one command.

    python -m scripts.run_draws                 # sequential, resuming what already exists
    python -m scripts.run_draws --workers 3     # three training processes in parallel
    python -m scripts.run_draws --force         # retrain even if the report exists

Ten balanced random scaffold draws at the reference recipe, a crossed initialisation check on the first
three draws (so run-to-run noise can be separated from draw-to-draw spread), one 100k-corpus run on draw 0
(so corpus and protocol are not changed together), and the three classical baselines on each draw.

Every completed run is skipped on the next invocation, so an interrupted batch resumes rather than
restarting. Console output is appended to reports/retrain_log.txt as provenance.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DRAWS = list(range(10))
CROSSED_DRAWS = [0, 1, 2]
CROSSED_INITS = [1, 2]
LOG = Path("reports/retrain_log.txt")


def train_cmd(py: str, draw: int, seed: int, init: str, out: str, report: str) -> list[str]:
    return [py, "-m", "polyfold.train_real", "--split", "random", "--split-seed", str(draw),
            "--seed", str(seed), "--init", init, "--physics", "0.3", "--physics-mode", "loss",
            "--out", out, "--report", report]


def jobs(py: str, n_jobs: int) -> list[tuple[list[str], list[Path]]]:
    out: list[tuple[list[str], list[Path]]] = []
    for d in DRAWS:
        out.append((
            train_cmd(py, d, 0, "checkpoints/pretrained.pt",
                      f"checkpoints/model_draw{d}.pt", f"reports/draw{d}.json"),
            [Path(f"reports/draw{d}.json")],
        ))
    for d in CROSSED_DRAWS:
        for i in CROSSED_INITS:
            out.append((
                train_cmd(py, d, i, "checkpoints/pretrained.pt",
                          f"checkpoints/model_draw{d}_init{i}.pt", f"reports/draw{d}_init{i}.json"),
                [Path(f"reports/draw{d}_init{i}.json")],
            ))
    out.append((
        train_cmd(py, 0, 0, "checkpoints/pretrained_100k.pt",
                  "checkpoints/model_draw0_100k.pt", "reports/draw0_100k.json"),
        [Path("reports/draw0_100k.json")],
    ))
    for d in DRAWS:
        out.append((
            [py, "-m", "polyfold.baseline", "--split", "random", "--seed", str(d),
             "--n-jobs", str(n_jobs), "--gnn-report", f"reports/draw{d}.json",
             "--out", f"reports/baseline_draw{d}.json"],
            [Path(f"reports/baseline_draw{d}.json")],
        ))
    return out


def run(cmd: list[str], force: bool, produced: list[Path]) -> None:
    if not force and all(p.exists() for p in produced):
        print(f"skip (exists): {' '.join(str(p) for p in produced)}", flush=True)
        return
    line = f"\n$ {' '.join(cmd)}\n"
    print(line, end="", flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        t0 = time.time()
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        fh.write(proc.stdout)
        fh.write(f"\n[exit {proc.returncode} after {time.time() - t0:.0f} s]\n")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().splitlines()[-5:])
        raise SystemExit(f"command failed:\n{' '.join(cmd)}\n{tail}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate the split-draw replication.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=2, help="threads for the tree baselines")
    ap.add_argument("--workers", type=int, default=1, help="parallel training processes")
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    py = sys.executable
    LOG.parent.mkdir(exist_ok=True)

    all_jobs = jobs(py, args.jobs)
    if args.workers > 1 and args.worker is None:
        procs = []
        for k in range(args.workers):
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = str(max(2, (os.cpu_count() or 4) // args.workers // 2))
            procs.append(subprocess.Popen(
                [py, "-m", "scripts.run_draws", "--workers", str(args.workers), "--worker", str(k),
                 "--jobs", str(args.jobs), *(["--force"] if args.force else [])],
                env=env,
            ))
        fails = [p.wait() for p in procs]
        raise SystemExit(0 if all(f == 0 for f in fails) else 1)

    mine = [j for i, j in enumerate(all_jobs) if args.worker is None or i % args.workers == args.worker]
    for cmd, produced in mine:
        run(cmd, args.force, produced)

    if args.worker is None:
        run([py, "-m", "scripts.split_draws"], True, [])
        run([py, "-m", "scripts.make_tables"], True, [])


if __name__ == "__main__":
    main()
