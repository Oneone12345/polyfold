"""Aggregate the seed replication runs into one variance report.

The corpus-scaling claim in README.md ("6.7x more pretraining data does not help, and
hurts interval coverage") was originally supported by a single seed per corpus. This
script turns the replica runs into mean +/- sd, so the claim can be checked against
run-to-run noise instead of asserted.

Seed 0 is the archived run for each corpus (v0.4 for 15k, v0.5 for 100k); seed 1 and 2
are the replication runs. All six share the split, the recipe and the epoch budget; only
the weight initialisation (and the pretraining sample order) changes.

Usage:
    python -m scripts.seed_variance
"""

import json
import os
import statistics as st

REPORTS = "reports"

# corpus -> (seed 0 artifact, {seed: artifact})
RUNS = {
    "15k": ("real_metrics_v04.json", {1: "seed1_15k.json", 2: "seed2_15k.json"}),
    "100k": ("real_metrics_v05.json", {1: "seed1_100k.json", 2: "seed2_100k.json"}),
}


def load(name):
    path = os.path.join(REPORTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarise(rows):
    def col(key):
        return [r[key] for r in rows if r[key] is not None]

    def ms(key):
        vals = col(key)
        if not vals:
            return None
        return {
            "mean": round(st.mean(vals), 4),
            "sd": round(st.stdev(vals), 4) if len(vals) > 1 else None,
            "n": len(vals),
        }

    return {
        "seeds": [r["seed"] for r in rows],
        "test_mae": ms("test_mae"),
        "val_mae": ms("val_mae"),
        "cov95": ms("cov95"),
        "width95": ms("width95"),
        "per_seed": rows,
    }


def main():
    out = {"note": "seed 0 is the archived run; sd is over all available seeds", "corpora": {}}
    table = {}

    for corpus, (seed0_file, replicas) in RUNS.items():
        rows = []
        base = load(seed0_file)
        if base is not None:
            rows.append(
                {
                    "seed": base.get("seed", 0),
                    "test_mae": base["test"]["mae"],
                    "val_mae": base.get("best_val_mae"),
                    "cov95": base["coverage"]["95"],
                    "width95": base["coverage"].get("width95"),
                }
            )
        for seed, fname in replicas.items():
            rep = load(fname)
            if rep is None:
                print(f"  missing {fname}, skipped")
                continue
            rows.append(
                {
                    "seed": rep.get("seed", seed),
                    "test_mae": rep["test"]["mae"],
                    "val_mae": rep.get("best_val_mae"),
                    "cov95": rep["coverage"]["95"],
                    "width95": rep["coverage"].get("width95"),
                }
            )
        rows.sort(key=lambda r: r["seed"])
        out["corpora"][corpus] = summarise(rows)
        table[corpus] = rows

    # Paired comparison per seed: does the larger corpus move test MAE at all?
    diffs = []
    for seed in sorted(set(r["seed"] for r in table.get("15k", [])) & set(r["seed"] for r in table.get("100k", []))):
        a = next(r for r in table["15k"] if r["seed"] == seed)
        b = next(r for r in table["100k"] if r["seed"] == seed)
        diffs.append(
            {
                "seed": seed,
                "d_test_mae_100k_minus_15k": round(b["test_mae"] - a["test_mae"], 4),
                "d_cov95": round(b["cov95"] - a["cov95"], 5),
            }
        )
    if diffs:
        dm = [d["d_test_mae_100k_minus_15k"] for d in diffs]
        dc = [d["d_cov95"] for d in diffs]
        out["paired"] = {
            "per_seed": diffs,
            "mean_d_test_mae": round(st.mean(dm), 4),
            "sd_d_test_mae": round(st.stdev(dm), 4) if len(dm) > 1 else None,
            "mean_d_cov95": round(st.mean(dc), 5),
            "sd_d_cov95": round(st.stdev(dc), 5) if len(dc) > 1 else None,
            "n": len(diffs),
        }

    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, "seed_variance.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nwrote {path}\n")
    print(f"{'corpus':8s} {'n':>2s} {'test MAE':>18s} {'val MAE':>16s} {'cov95':>16s}")
    for corpus, s in out["corpora"].items():
        def fmt(k, unit=""):
            v = s[k]
            if not v:
                return "n/a"
            if v["sd"] is None:
                return f"{v['mean']:.2f}{unit} (n=1)"
            return f"{v['mean']:.2f} +/- {v['sd']:.2f}{unit}"

        print(f"{corpus:8s} {s['test_mae']['n']:2d} {fmt('test_mae',' K'):>18s} "
              f"{fmt('val_mae',' K'):>16s} {fmt('cov95'):>16s}")

    if "paired" in out:
        p = out["paired"]
        print(f"\npaired (100k - 15k), n={p['n']}: "
              f"test MAE {p['mean_d_test_mae']:+.2f} +/- {p['sd_d_test_mae']:.2f} K, "
              f"cov95 {p['mean_d_cov95']:+.3f} +/- {p['sd_d_cov95']:.3f}")


if __name__ == "__main__":
    main()
