"""Aggregate the split-draw replication into one table, with uncertainty.

Ten random scaffold draws, a crossed seed check on the first three (init seeds
0/1/2 on the same split), and one 100k-corpus run on draw 0, so that protocol,
draw and seed effects can be read separately instead of being collapsed into
one number.

Run from the repository root:

    python -m scripts.split_draws

Reads the per-run reports, writes reports/split_draws.json and prints the table.
Nothing is retrained.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import stats

DRAWS = list(range(10))
LEGACY_GNN = "reports/real_metrics_v05.json"
LEGACY_BASE = "reports/baseline_classic.json"
CROSSED_INITS = (1, 2)
CROSSED_DRAWS = (0, 1, 2)
CORPUS_100K = "reports/draw0_100k.json"


def _load(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row(draw: int) -> Dict:
    gnn_path = f"reports/draw{draw}.json"
    base_path = f"reports/baseline_draw{draw}.json"
    gnn = _load(gnn_path)
    base = _load(base_path)
    mae = float(gnn["test"]["mae"])
    xgb = float(base["models"]["XGBoost"]["mae"])
    rf = float(base["models"]["Random forest (500 trees)"]["mae"])
    split = gnn["data"]["split"]
    return {
        "draw": draw,
        "gnn_report": gnn_path,
        "baseline_report": base_path,
        "n_train": split["n_train"],
        "n_val": split["n_val"],
        "n_test": split["n_test"],
        "test_scaffolds": split["test_scaffolds"],
        "test_fraction": split["test_fraction"],
        "gnn_mae": mae,
        "xgb_mae": xgb,
        "rf_mae": rf,
        "gnn_minus_xgb": mae - xgb,
    }


def _mean_ci(x: np.ndarray) -> Dict:
    n = len(x)
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    chi2 = stats.chi2.ppf([0.025, 0.975], n - 1)
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "mean_ci95": [m - half, m + half],
        "sd_ci95": [float(math.sqrt((n - 1) * sd**2 / chi2[1])), float(math.sqrt((n - 1) * sd**2 / chi2[0]))],
        "range": [float(np.min(x)), float(np.max(x))],
        "observed_range": float(np.max(x) - np.min(x)),
    }


def main() -> None:
    rows: List[Dict] = [_row(d) for d in DRAWS]

    gnn = np.array([r["gnn_mae"] for r in rows])
    gaps = np.array([r["gnn_minus_xgb"] for r in rows])

    legacy_gnn = float(_load(LEGACY_GNN)["test"]["mae"])
    legacy_xgb = float(_load(LEGACY_BASE)["models"]["XGBoost"]["mae"])

    crossed: List[Dict] = []
    for d in CROSSED_DRAWS:
        vals = [rows[d]["gnn_mae"]]
        for i in CROSSED_INITS:
            rep = _load(f"reports/draw{d}_init{i}.json")
            vals.append(float(rep["test"]["mae"]))
        crossed.append(
            {
                "draw": d,
                "mae_by_init": vals,
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "range": float(max(vals) - min(vals)),
            }
        )

    init_sds = np.array([c["sd"] for c in crossed])
    corpus_100k = _load(CORPUS_100K)
    corpus_100k_mae = float(corpus_100k["test"]["mae"])
    corpus_100k_rows = int(corpus_100k["provenance"]["pretrain"]["corpus_rows"])

    summary = {
        "draws": [r["draw"] for r in rows],
        "gnn": _mean_ci(gnn),
        "gap_gnn_minus_xgb": _mean_ci(gaps),
        "gap_sign": {
            "negative": int(np.sum(gaps < 0)),
            "positive": int(np.sum(gaps > 0)),
            "sign_test_p": float(stats.binomtest(int(np.sum(gaps < 0)), len(gaps), 0.5).pvalue),
        },
        "legacy": {"gnn_mae": legacy_gnn, "xgb_mae": legacy_xgb, "gap": legacy_gnn - legacy_xgb},
        "protocol_effect_100k": {
            "legacy_split_100k": legacy_gnn,
            "random_draw0_100k": corpus_100k_mae,
            "delta": legacy_gnn - corpus_100k_mae,
            "note": "same corpus and recipe; only the split differs",
        },
        "corpus_control": {
            "draw0_15k": rows[0]["gnn_mae"],
            "draw0_100k": corpus_100k_mae,
            "delta": corpus_100k_mae - rows[0]["gnn_mae"],
            "corpus_rows": corpus_100k_rows,
        },
        "crossed_seed": {
            "draws": [c["draw"] for c in crossed],
            "detail": crossed,
            "mean_within_draw_sd": float(np.mean(init_sds)),
            "max_within_draw_sd": float(np.max(init_sds)),
        },
        "reading": (
            f"Ten balanced random draws give {np.mean(gnn):.2f} +/- {np.std(gnn, ddof=1):.2f} K "
            f"(sd), observed range {np.max(gnn) - np.min(gnn):.2f} K. The GNN-XGBoost gap is "
            f"{np.mean(gaps):+.2f} +/- {np.std(gaps, ddof=1):.2f} K with a 95% CI that "
            f"{'includes' if np.mean(gaps) - 1.96 * np.std(gaps, ddof=1) / math.sqrt(len(gaps)) < 0 else 'excludes'} zero. "
            f"Within-draw init sd is {np.mean(init_sds):.2f} K on the three crossed draws."
        ),
    }

    payload = {"draws": rows, "summary": summary}
    out = Path("reports/split_draws.json")
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"{'draw':>4s} {'n_test':>6s} {'scaf':>5s} {'GNN':>7s} {'XGB':>7s} {'gap':>7s}")
    for r in rows:
        print(
            f"{r['draw']:4d} {r['n_test']:6d} {r['test_scaffolds']:5d} "
            f"{r['gnn_mae']:7.2f} {r['xgb_mae']:7.2f} {r['gnn_minus_xgb']:+7.2f}"
        )
    print()
    print(summary["reading"])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
