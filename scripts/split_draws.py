"""Aggregate the split-draw replication into one table.

The question this answers is the one a referee asks about a single random
scaffold split: if the Murcko groups had been shuffled with a different seed,
would the GNN-versus-XGBoost comparison have come out the other way? Four
draws are available - the deterministic legacy ordering plus three random
orderings (split seeds 0, 1, 2), each evaluated with the same features and the
same training budget.

Run from the repository root:

    python -m scripts.split_draws

Reads the per-run reports, writes reports/split_draws.json and prints the
table. Nothing is retrained.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

DRAWS = [
    ("legacy (deterministic)", "reports/real_metrics_v05.json", "reports/baseline_classic.json"),
    ("random, split seed 0", "reports/real_metrics_random_s0.json", "reports/baseline_random.json"),
    ("random, split seed 1", "reports/real_metrics_random_split1.json", "reports/baseline_random_split1.json"),
    ("random, split seed 2", "reports/real_metrics_random_split2.json", "reports/baseline_random_split2.json"),
]

# Second initialisation on the split-0 draw; reported alongside, not averaged in
SECOND_INIT = ("random, split seed 0, init seed 1", "reports/real_metrics_random_s1.json", None)


def _load(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row(label: str, gnn_path: str, base_path: str | None) -> Dict:
    gnn = _load(gnn_path)
    row = {
        "draw": label,
        "gnn_report": gnn_path,
        "gnn_mae": float(gnn["test"]["mae"]),
        "gnn_rmse": float(gnn["test"]["rmse"]),
        "gnn_r2": float(gnn["test"]["r2"]),
    }
    if base_path:
        base = _load(base_path)
        row["n_test"] = base.get("n_test")
        row["xgb_mae"] = float(base["models"]["XGBoost"]["mae"])
        row["rf_mae"] = float(base["models"]["Random forest (500 trees)"]["mae"])
        row["ridge_mae"] = float(base["models"]["Ridge regression"]["mae"])
        row["gnn_minus_xgb"] = row["gnn_mae"] - row["xgb_mae"]
    return row


def main() -> None:
    rows: List[Dict] = [_row(*d) for d in DRAWS]
    rows.append(_row(*SECOND_INIT))

    comparable = [r for r in rows if "gnn_minus_xgb" in r]
    diffs = sorted(r["gnn_minus_xgb"] for r in comparable)
    maes = sorted(r["gnn_mae"] for r in comparable)
    summary = {
        "n_draws": len(comparable),
        "gnn_mae_range": [maes[0], maes[-1]],
        "gnn_mae_spread": maes[-1] - maes[0],
        "gnn_minus_xgb_range": [diffs[0], diffs[-1]],
        "gnn_minus_xgb_abs_max": max(abs(d) for d in diffs),
        "gnn_better_on_n_draws": sum(1 for d in diffs if d < 0),
        "xgb_better_on_n_draws": sum(1 for d in diffs if d > 0),
        "reading": (
            "Across the four draws the absolute MAE of one unchanged architecture moves by "
            f"{maes[-1] - maes[0]:.2f} K, while the GNN-XGBoost difference stays within "
            f"+/-{max(abs(d) for d in diffs):.2f} K and changes sign. No architecture ranking is "
            "supported at this training-set size; the draw sets the number."
        ),
    }

    payload = {"draws": rows, "summary": summary}
    out = Path("reports/split_draws.json")
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"{'draw':34s} {'GNN':>8s} {'XGBoost':>8s} {'RF':>7s} {'GNN-XGB':>8s}")
    for r in rows:
        if "gnn_minus_xgb" in r:
            print(
                f"{r['draw']:34s} {r['gnn_mae']:8.2f} {r['xgb_mae']:8.2f} "
                f"{r['rf_mae']:7.2f} {r['gnn_minus_xgb']:+8.2f}"
            )
        else:
            print(f"{r['draw']:34s} {r['gnn_mae']:8.2f} {'-':>8s} {'-':>7s} {'-':>8s}")
    print()
    print(summary["reading"])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
