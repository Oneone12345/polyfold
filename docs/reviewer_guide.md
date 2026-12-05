# Reviewer guide: what to check, in what order, and what should fail

This page is for a reader who has half an hour and wants to know whether the numbers in `README.md` are
real. Everything runs offline: the two data tables and all 26 archived checkpoints are committed. Two
checks (the draw aggregation and the label-noise bound) read reports only and need no weights.

## 0. Setup (about two minutes)

```
python -m venv .venv
.venv\Scripts\activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## 1. Do the archived metrics reproduce from the weights? (10-15 minutes)

```
python -m scripts.verify_artifacts
```

Expected: `checkpoints verified: 26 / 26`, `FAILURES: 0`, exit code 0. The script rebuilds each split
itself, loads the checkpoint, recomputes MAE, RMSE, R2, the training-median baseline, both coverage
numbers and the per-region errors, and compares against the JSON at a 1e-6 relative tolerance. The 26
pairs are: 5 legacy models, 4 seed-replication models, the 10 draws, 6 crossed initialisations and the
100k corpus control.

If a checkpoint is missing the script prints `NOT VERIFIED (checkpoint absent)`; it then exits 2, not 0,
so a partial checkout cannot look like a pass. Pass `--allow-partial` only if you meant to check a subset.

## 2. Do the smoke tests pass? (about two minutes)

```
python -m pytest tests
```

Expected: `12 passed`. The important one is `test_scaffold_split_has_no_overlap`: it runs ten seeds on
the real 7,367-row table and asserts zero scaffold overlap, row conservation and a test fraction in
8-12%. That is the regression test for the splitter bug found in the v0.9.0 review.

## 3. Recompute the seed spread (about five seconds)

```
python -m scripts.seed_variance
```

Expected: 14.9k `32.55 +/- 1.10 K`, 100k `32.62 +/- 0.68 K`, paired `+0.08 +/- 1.66 K`. It reads the six
archived per-seed reports and rewrites `reports/seed_variance.json`, so the table in result 4 is derived,
not transcribed.

## 4. Recompute the classical baselines (about three minutes)

```
set OMP_NUM_THREADS=2
python -m polyfold.baseline
```

Expected on the legacy split: Ridge 43.17, random forest 37.44, XGBoost 35.50-35.68 (histogram binning
moves it by about 0.2 K between xgboost builds). Add `--split random --seed 0` for a draw; the archived
per-draw baselines are `reports/baseline_draw0.json` ... `baseline_draw9.json`.

## 5. Recompute the ten-draw table (about five seconds)

```
python -m scripts.split_draws
```

Expected: ten rows, GNN 26.28-29.62 K, `mean +/- sd 27.57 +/- 0.99`, and `GNN minus XGBoost
-0.23 +/- 1.30 K` with 5 of 10 draws favouring the tree. It also prints the components the README quotes
separately: within-draw initialisation sd 0.66 K, the 100k corpus control (+0.35 K on draw 0), and the
protocol difference at fixed corpus (33.10 vs 29.97 K).

## 6. Is the README table actually derived from the reports? (about five seconds)

```
python -m scripts.make_tables --check
```

Expected: `README.md tables match the reports`. The table between the `BEGIN GENERATED` markers is
written by that script; if someone edits a number by hand, this fails. That is how the wrong 736/367 row
in v0.9.0 would have been caught.

## 7. Recompute the label-noise bound (about ten seconds)

```
python -m scripts.label_noise
```

Expected: 115 skeletons with more than one row, 252 rows (3.4% of the table), median within-cluster Tg
spread 23 K, p90 79 K. It is an upper bound on label noise, not a measurement: the table carries no
molecular weight, so part of each spread is real chain-length dependence.

## 8. Where each headline number comes from

| Claim | File | Field |
|---|---|---|
| 27.57 +/- 0.99 K over ten balanced draws | `reports/split_draws.json` | `summary.gnn` |
| GNN - XGBoost -0.23 +/- 1.30 K | `reports/split_draws.json` | `summary.gap_gnn_minus_xgb` |
| Within-draw init sd 0.21-1.22 K | `reports/split_draws.json` | `summary.crossed_seed.detail` |
| Protocol effect 3.13 K at 100k corpus | `reports/split_draws.json` | `summary.protocol_effect_100k` |
| Corpus effect +0.35 K on draw 0 | `reports/split_draws.json` | `summary.corpus_control` |
| 33.10 K legacy, validation-selected | `reports/real_metrics_v05.json` | `test.mae` |
| 32.72 K legacy, test-selected | `reports/real_metrics_v04.json` | `test.mae` |
| Seed sd 1.10 / 0.68 K | `reports/seed_variance.json` | `corpora.*.test_mae.sd` |
| Bootstrap intervals | `reports/bootstrap_ci.json` | `v0_5`, `v0_4`, `v0_3` |
| Label-noise bound | `reports/label_noise.json` | `spread_K` |
| Composition vs sequence decomposition | `reports/seq_variance.json` | `EA`, `IP` |

## 9. Claims that are deliberately not made

These were in earlier versions and are withdrawn; a review draft that cites them is citing a superseded
version.

1. "The split draw moves the number by 10 K." That compared a legacy-split 100k run against a random-split
   14.9k run, on a splitter that produced one 164-row test set. At fixed corpus and recipe the protocol is
   3.1 K and the draw sd is 1.0 K.
2. "32.7 K, 8.3% better than XGBoost." The legacy gap is 2.40 K (-6.8%), its bootstrap interval covers the
   tree, and over ten draws the gap is -0.23 +/- 1.30 K.
3. "Interval quality runs opposite to accuracy." v0.4 was better than v0.5 on both axes (32.72 K / 92.0%
   versus 33.10 K / 87.6%).
4. "Scaling the pretraining corpus degraded interval coverage." Over three seeds the MAE difference is
   +0.08 +/- 1.66 K and the coverage shift is -2.9 points at sign-test p = 0.125: directional only.
5. "The chain channel was the largest module in copolymer EA/IP." Composition dominates the ablation; the
   ratio is 3.8:1 (EA) and 4.0:1 (IP).

## 10. Known weaknesses, ordered by how much of the error they explain

1. **Label noise in the source table.** 115 near-duplicate clusters, median within-cluster spread 23 K and
   p90 79 K. No model on this table can be shown to be better than a few kelvin.
2. **No molecular weight anywhere in the accessible data.** This removes Fox-Flory as a testable
   relationship and makes chain-length effects unidentifiable (result 5).
3. **The archived headline uses a deterministic split** whose test set is 736 singleton scaffolds and
   whose train/test medians differ by 106.5 K. It is kept for artifact continuity, with the random
   protocol reported next to it; the two are 3.1 K apart.
4. **Small-n replication.** Ten draws and three initialisation seeds per draw: the 95% CI on the draw sd
   is [0.68, 1.80] K, so the spread itself is uncertain by a factor of two.
5. **No 3D structure**, so hydrogen-bond and dipole dominated systems are systematically off, and the
   high-Tg region (41 K) is worse than the average.
6. **No CI.** The suite is 12 tests and is not run automatically; the repository deliberately contains no
   workflow file. `scripts/make_tables --check` is the one check designed to be run by a machine.

## 11. If something does not reproduce

Open an issue with: the command, the Python and torch versions, the first mismatching field name, and the
commit you checked out. A mismatch at 1e-6 on CPU is usually a different BLAS or a different xgboost
build; a mismatch in the third decimal is a real problem and worth reporting.
