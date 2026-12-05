"""Generate the Markdown tables that are derived from archived reports.

Transcribing numbers from a report into the README by hand is how v0.9.0 ended up with a
736/367 row that was really 736/420. This script reads the reports and writes the blocks
between the marker comments in README.md, so the table cannot drift from the artifact.

    python -m scripts.make_tables          # rewrite the blocks in place
    python -m scripts.make_tables --check  # exit 1 if README is out of date (for CI)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

README = Path("README.md")
BEGIN = "<!-- BEGIN GENERATED: split-draws -->"
END = "<!-- END GENERATED: split-draws -->"
DRAWS = list(range(10))


def load(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def block() -> str:
    rows = []
    gnn, gaps = [], []
    for d in DRAWS:
        g = load(f"reports/draw{d}.json")
        b = load(f"reports/baseline_draw{d}.json")
        mae = float(g["test"]["mae"])
        xgb = float(b["models"]["XGBoost"]["mae"])
        rf = float(b["models"]["Random forest (500 trees)"]["mae"])
        split = g["data"]["split"]
        gnn.append(mae)
        gaps.append(mae - xgb)
        rows.append(
            f"| {d} | {split['n_test']} | {split['test_scaffolds']} | {mae:.2f} | {xgb:.2f} | {rf:.2f} | {mae - xgb:+.2f} |"
        )

    mean = statistics.fmean(gnn)
    sd = statistics.stdev(gnn)
    lines = [
        BEGIN,
        "| Draw | Test rows | Test scaffolds | PolyFold GNN | XGBoost | Random forest | GNN - XGB |",
        "|---|---|---|---|---|---|---|",
        *rows,
        f"| **mean +/- sd** | | | **{mean:.2f} +/- {sd:.2f}** | | | **{statistics.fmean(gaps):+.2f}** |",
        END,
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate the derived Markdown tables in README.md.")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = README.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        raise SystemExit("marker comments not found in README.md")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = head + block() + tail

    if args.check:
        if new != text:
            print("README.md is out of date; run python -m scripts.make_tables")
            sys.exit(1)
        print("README.md tables match the reports")
        return
    README.write_text(new, encoding="utf-8")
    print("rewrote the generated block in README.md")


if __name__ == "__main__":
    main()
