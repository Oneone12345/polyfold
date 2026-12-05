"""Variance decomposition of sequence effects in the copolymer DFT table.

Why
---
``polyfold/copo.py``'s ``no_chain`` variant removes *both* the composition
features (fracA/fracB) and the sequence-type one-hot. Because the symmetric pair
representation ``[zA, zB, |zA - zB|, zA * zB]`` cannot distinguish "A is 80%"
from "B is 80%", the reported +233% / +350% degradation cannot be attributed to
sequence modelling. This script separates the two factors without training any
model.

Data design (polybench_chemprop.csv, 42,966 rows)
-------------------------------------------------
6,138 monomer pairs x 3 compositions (0.25, 0.5, 0.75) x {block, random},
plus 6,138 alternating rows at 1:1. A complete crossed design with one
observation per cell; labels are deterministic DFT output, so within-cell
variance is pure sequence effect, not measurement noise.

Usage
-----
    python -m scripts.seq_variance        # or: .venv/Scripts/python.exe scripts/seq_variance.py
Writes reports/seq_variance.json.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "polybench_chemprop.csv"
OUT = ROOT / "reports" / "seq_variance.json"

PROPS = {"EA": "EA (eV)", "IP": "IP (eV)"}
TYPES = ["alternating", "random", "block"]


def load(rows=None):
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    out = []
    for r in rows:
        a, b = r["monoA"], r["monoB"]
        fa, fb = float(r["fracA"]), float(r["fracB"])
        # Canonicalise: order the pair lexicographically and record the mole
        # fraction of the lexicographically smaller monomer.
        if a <= b:
            pair, frac = (a, b), fa
        else:
            pair, frac = (b, a), fb
        out.append(
            dict(
                pair=pair,
                frac=round(frac, 4),
                ptype=r["poly_type"],
                EA=float(r["EA (eV)"]),
                IP=float(r["IP (eV)"]),
            )
        )
    return out


def ss_decomp(records, prop, key_a, key_b):
    """Two-level nested decomposition: SS_total = SS_a + SS_b|a + SS_resid.

    Requires a balanced design (equal observations per (key_a, key_b) cell).
    """
    cell = defaultdict(list)
    for r in records:
        cell[(r[key_a], r[key_b])].append(r[prop])
    sizes = {len(v) for v in cell.values()}
    if len(sizes) != 1:
        raise ValueError(f"design not balanced: cell sizes {sizes}")
    n_rep = sizes.pop()

    groups = defaultdict(list)
    for (ka, kb), vals in cell.items():
        groups[ka].append(np.mean(vals))

    allv = np.array([r[prop] for r in records])
    grand = allv.mean()
    ss_tot = float(((allv - grand) ** 2).sum())

    ss_a = sum(len(v) * n_rep * (np.mean(v) - grand) ** 2 for v in groups.values())
    ss_b = 0.0
    for ka, cells in groups.items():
        gm = np.mean(cells)
        for k, vals in cell.items():
            if k[0] == ka:
                ss_b += len(vals) * (np.mean(vals) - gm) ** 2
    ss_resid = ss_tot - ss_a - ss_b
    return dict(
        ss_total=ss_tot,
        ss_between_a=float(ss_a),
        ss_between_b_within_a=float(ss_b),
        ss_resid=float(ss_resid),
        eta2_a=float(ss_a / ss_tot),
        eta2_b=float(ss_b / ss_tot),
        eta2_resid=float(ss_resid / ss_tot),
        n_obs=len(records),
        n_a=len(groups),
        n_cells=len(cell),
    )


def main():
    rows = load()
    rep = {"n_rows": len(rows), "source": CSV.name}

    # ---------- 1. 1:1 slice with all three sequence types ----------
    half = [r for r in rows if abs(r["frac"] - 0.5) < 1e-6]
    assert len(half) == 6138 * 3, len(half)

    rep["at_1to1"] = {}
    for name in PROPS:
        rep["at_1to1"][name] = ss_decomp(half, name, "pair", "ptype")

    for name in PROPS:
        cell = {(r["pair"], r["ptype"]): r[name] for r in half}
        pairs = sorted({r["pair"] for r in half})
        grand = np.mean(list(cell.values()))
        type_mean = {t: np.mean([cell[(p, t)] for p in pairs]) for t in TYPES}
        ss_type = sum(len(pairs) * (type_mean[t] - grand) ** 2 for t in TYPES)
        ss_tot = sum((v - grand) ** 2 for v in cell.values())
        rep["at_1to1"][name]["ss_type_main"] = float(ss_type)
        rep["at_1to1"][name]["eta2_type_main"] = float(ss_type / ss_tot)
        rep["at_1to1"][name]["eta2_pair_by_type"] = float(
            1 - ss_type / ss_tot - rep["at_1to1"][name]["eta2_a"]
        )
        rep["at_1to1"][name]["type_means"] = {t: float(v) for t, v in type_mean.items()}

    # ---------- 2. spread across the three sequence types ----------
    rep["range_at_1to1"] = {}
    for name in PROPS:
        byp = defaultdict(dict)
        for r in half:
            byp[r["pair"]][r["ptype"]] = r[name]
        rng = {p: max(v.values()) - min(v.values()) for p, v in byp.items()}
        arr = np.array(list(rng.values()))
        worst = max(rng, key=rng.get)
        rep["range_at_1to1"][name] = dict(
            median=float(np.median(arr)),
            mean=float(arr.mean()),
            q25=float(np.percentile(arr, 25)),
            q75=float(np.percentile(arr, 75)),
            q90=float(np.percentile(arr, 90)),
            q99=float(np.percentile(arr, 99)),
            max=float(arr.max()),
            frac_above_0p1=float((arr > 0.1).mean()),
            frac_above_0p45=float((arr > 0.45).mean()),
            worst_pair=[worst[0][:60], worst[1][:60]],
            worst_values={t: float(v) for t, v in byp[worst].items()},
        )

    # ---------- 3. composition effect at fixed sequence type ----------
    rep["composition_effect"] = {}
    for name in PROPS:
        bypt = defaultdict(dict)
        for r in rows:
            bypt[(r["pair"], r["ptype"])][r["frac"]] = r[name]
        spread = [
            max(v.values()) - min(v.values()) for v in bypt.values() if len(v) == 3
        ]
        arr = np.array(spread)
        rep["composition_effect"][name] = dict(
            n=int(arr.size),
            median=float(np.median(arr)),
            mean=float(arr.mean()),
            q90=float(np.percentile(arr, 90)),
            max=float(arr.max()),
        )

    # ---------- 4. layered decomposition ----------
    # 4a. per sequence type, pair -> composition (balanced, 18,414 rows each)
    rep["decomp_by_type"] = {}
    for name in PROPS:
        rep["decomp_by_type"][name] = {}
        for t in TYPES:
            sub = [r for r in rows if r["ptype"] == t]
            rep["decomp_by_type"][name][t] = ss_decomp(sub, name, "pair", "frac")

    # 4b. type variance within cell, split by composition
    rep["type_within_cell"] = {}
    for name in PROPS:
        rep["type_within_cell"][name] = {}
        for label, sel in [
            ("1to1", lambda f: abs(f - 0.5) < 1e-6),
            ("1to3", lambda f: abs(f - 0.25) < 1e-6 or abs(f - 0.75) < 1e-6),
        ]:
            sub = [r for r in rows if sel(r["frac"])]
            byc = defaultdict(list)
            for r in sub:
                byc[(r["pair"], r["frac"])].append(r[name])
            grand = np.mean([r[name] for r in sub])
            ss_within = sum(sum((x - np.mean(v)) ** 2 for x in v) for v in byc.values())
            ss_tot = sum((r[name] - grand) ** 2 for r in sub)
            rep["type_within_cell"][name][label] = dict(
                n_rows=len(sub), ss_within=float(ss_within),
                ss_total=float(ss_tot), eta2=float(ss_within / ss_tot),
            )

    # ---------- 5. full three-way ANOVA (block + random, 6138 x 3 x 2) ----------
    rep["three_way"] = {}
    for name in PROPS:
        sub = [r for r in rows if r["ptype"] in ("block", "random")]
        pairs = sorted({r["pair"] for r in sub})
        comps = sorted({r["frac"] for r in sub})
        types = ["block", "random"]
        val = {(r["pair"], r["frac"], r["ptype"]): r[name] for r in sub}
        assert len(val) == len(pairs) * len(comps) * len(types)
        X = np.array(
            [val[(p, c, t)] for p in pairs for c in comps for t in types]
        ).reshape(len(pairs), len(comps), len(types))
        P, C, T = X.shape
        m = X.mean()
        ss_tot = float(((X - m) ** 2).sum())
        a, b, c = X.mean(axis=(1, 2)), X.mean(axis=(0, 2)), X.mean(axis=(0, 1))
        ab, ac, bc = X.mean(axis=2), X.mean(axis=1), X.mean(axis=0)
        ss = {
            "pair": C * T * ((a - m) ** 2).sum(),
            "composition": P * T * ((b - m) ** 2).sum(),
            "type": P * C * ((c - m) ** 2).sum(),
            "pair x composition": T * ((ab - a[:, None] - b[None, :] + m) ** 2).sum(),
            "pair x type": C * ((ac - a[:, None] - c[None, :] + m) ** 2).sum(),
            "composition x type": P * ((bc - b[:, None] - c[None, :] + m) ** 2).sum(),
        }
        ss["3-way"] = ss_tot - sum(ss.values())
        rep["three_way"][name] = {
            "ss_total": ss_tot,
            "n": int(X.size),
            "ss": {k: float(v) for k, v in ss.items()},
            "eta2": {k: float(v / ss_tot) for k, v in ss.items()},
        }

    # ---------- 6. oracle MAE ladder (conditional median) ----------
    rep["oracle"] = {}
    for name in PROPS:
        allv = np.array([r[name] for r in rows])
        grand = allv.mean()
        by_pair = defaultdict(list)
        by_pt = defaultdict(list)
        by_pc = defaultdict(list)
        by_cell = defaultdict(list)
        for r in rows:
            by_pair[r["pair"]].append(r[name])
            by_pt[(r["pair"], r["ptype"])].append(r[name])
            by_pc[(r["pair"], r["frac"])].append(r[name])
            by_cell[(r["pair"], r["frac"], r["ptype"])].append(r[name])

        pm = {k: np.mean(v) for k, v in by_pair.items()}
        ptm = {k: np.mean(v) for k, v in by_pt.items()}
        pcm = {k: np.mean(v) for k, v in by_pc.items()}
        mae_g = float(np.mean(np.abs(allv - grand)))
        mae_p = float(np.mean(np.abs(allv - np.array([pm[r["pair"]] for r in rows]))))
        mae_pt = float(
            np.mean(np.abs(allv - np.array([ptm[(r["pair"], r["ptype"])] for r in rows])))
        )
        mae_pc = float(
            np.mean(np.abs(allv - np.array([pcm[(r["pair"], r["frac"])] for r in rows])))
        )

        # MAE is minimised by the conditional median, not the mean; report both.
        med = {k: np.median(v) for k, v in by_pair.items()}
        med_pt = {k: np.median(v) for k, v in by_pt.items()}
        med_pc = {k: np.median(v) for k, v in by_pc.items()}
        med_p = float(np.mean(np.abs(allv - np.array([med[r["pair"]] for r in rows]))))
        med_pt_v = float(
            np.mean(np.abs(allv - np.array([med_pt[(r["pair"], r["ptype"])] for r in rows])))
        )
        med_pc_v = float(
            np.mean(np.abs(allv - np.array([med_pc[(r["pair"], r["frac"])] for r in rows])))
        )

        rep["oracle"][name] = dict(
            sigma=float(allv.std()),
            mae_global=mae_g,
            mae_pair_only=mae_p,
            mae_pair_type=mae_pt,
            mae_pair_comp=mae_pc,
            med_pair_only=med_p,
            med_pair_type=med_pt_v,
            med_pair_comp=med_pc_v,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- print ----------
    print("=" * 74)
    print("1) 1:1 composition, all three sequence types (6,138 pairs x 3 = 18,414 rows)")
    print("=" * 74)
    for name in PROPS:
        d = rep["at_1to1"][name]
        print(
            f"{name}: eta2(pair)={d['eta2_a']*100:5.1f}%  "
            f"eta2(type main)={d['eta2_type_main']*100:5.2f}%  "
            f"eta2(pair x type)={d['eta2_pair_by_type']*100:5.1f}%"
        )
        tm = d["type_means"]
        print(
            f"      type means: alt={tm['alternating']:.3f}  random={tm['random']:.3f}  "
            f"block={tm['block']:.3f}  (spread {max(tm.values())-min(tm.values()):.4f} eV)"
        )

    print("=" * 74)
    print("2) spread across the three sequence types at fixed composition")
    print("=" * 74)
    for name in PROPS:
        r = rep["range_at_1to1"][name]
        print(
            f"{name}: median {r['median']:.3f}  mean {r['mean']:.3f}  "
            f"p90 {r['q90']:.3f}  p99 {r['q99']:.3f}  max {r['max']:.3f} eV"
        )
        print(
            f"      >0.1 eV for {r['frac_above_0p1']*100:.1f}% of pairs; "
            f">0.45 eV for {r['frac_above_0p45']*100:.2f}%"
        )
        print(f"      largest: {r['worst_pair'][0]} + {r['worst_pair'][1]}")
        print(f"               {r['worst_values']}")

    print("=" * 74)
    print("3) composition effect (same pair and type, across 0.25/0.5/0.75)")
    print("=" * 74)
    for name in PROPS:
        r = rep["composition_effect"][name]
        print(
            f"{name}: median {r['median']:.3f}  mean {r['mean']:.3f}  "
            f"p90 {r['q90']:.3f}  max {r['max']:.3f} eV  (n={r['n']})"
        )

    print("=" * 74)
    print("4) layered decomposition (pair -> composition, per sequence type)")
    print("=" * 74)
    for name in PROPS:
        for t in TYPES:
            d = rep["decomp_by_type"][name][t]
            print(
                f"{name} {t:<11}: pair {d['eta2_a']*100:5.1f}%  "
                f"composition {d['eta2_b']*100:5.1f}%  "
                f"pair x comp {d['eta2_resid']*100:5.1f}%"
            )
        for lab, w in rep["type_within_cell"][name].items():
            print(
                f"      {name} type variance within cell [{lab}] = {w['eta2']*100:5.2f}%"
                f"  (n={w['n_rows']})"
            )

    print("=" * 74)
    print("5) full three-way ANOVA (block + random, 6,138 x 3 x 2)")
    print("=" * 74)
    for name in PROPS:
        d = rep["three_way"][name]
        print(f"{name}  (n={d['n']}, SS_total={d['ss_total']:.1f})")
        for k, v in d["eta2"].items():
            print(f"      {k:<20} {v*100:6.2f}%")

    print("=" * 74)
    print("6) oracle MAE ladder (eV, best prediction given an information set)")
    print("=" * 74)
    for name in PROPS:
        o = rep["oracle"][name]
        print(f"{name}: sigma={o['sigma']:.3f}")
        print(f"      pair only            {o['mae_pair_only']:.4f}  (median {o['med_pair_only']:.4f})")
        print(f"      pair + sequence type {o['mae_pair_type']:.4f}  (median {o['med_pair_type']:.4f})")
        print(f"      pair + composition   {o['mae_pair_comp']:.4f}  (median {o['med_pair_comp']:.4f})")
        base = o["med_pair_only"]
        print(
            f"      median-based reduction: composition {(1-o['med_pair_comp']/base)*100:5.1f}%"
            f" | sequence type {(1-o['med_pair_type']/base)*100:5.1f}%"
        )

    print("=" * 74)
    print("7) the two prices (read directly off section 6, eV)")
    print("=" * 74)
    for name in PROPS:
        o = rep["oracle"][name]
        p, pt, pc = o["med_pair_only"], o["med_pair_type"], o["med_pair_comp"]
        d_comp, d_seq = p - pc, p - pt
        print(
            f"{name}: composition removes {d_comp:.4f}  "
            f"sequence type removes {d_seq:.4f}  "
            f"ratio {d_comp/d_seq:.1f} : 1  "
            f"(sum {d_comp+d_seq:.4f} < total {p:.4f}; the difference is the synergy term)"
        )

    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
