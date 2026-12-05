# Reviewer guide: what to check, in what order, and what should fail

This page is for a reader who has ten minutes and wants to know whether the numbers in
`README.md` are real. Everything below runs offline: the two data tables and all seven
archived checkpoints are committed, so no download is needed. One check (the split-draw
table in section 5) reads reports only and needs no weights at all.

## 0. Setup (about one minute)

```
python -m venv .venv
.venv\Scripts\activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## 1. Do the archived metrics reproduce? (about two minutes)

```
python -m scripts.verify_artifacts
```

Expected: `checkpoints verified: 7 / 7`, `FAILURES: 0`. The script loads each checkpoint,
recomputes MAE, RMSE, R2, the training-median baseline, both coverage numbers and the
per-region errors from the split it rebuilds itself, and compares against the JSON with a
1e-6 relative tolerance. If a checkpoint is missing it prints
`NOT VERIFIED (checkpoint absent)` and returns 2 when nothing was checked - a partial run
cannot silently look like a pass.

## 2. Do the smoke tests pass? (about one minute)

```
python -m pytest tests -q
```

Expected: `12 passed`.

## 3. Recompute the seed spread (about five seconds)

```
python -m scripts.seed_variance
```

Expected: 15k `32.55 +/- 1.10 K`, 100k `32.62 +/- 0.68 K`, paired `+0.08 +/- 1.66 K`.
It reads the six archived per-seed reports and rewrites `reports/seed_variance.json` from
them, so the table in result 4 of the README is derived, not transcribed.

## 4. Recompute the baseline comparison (about two minutes)

```
set OMP_NUM_THREADS=2
python -m polyfold.baseline
```

Expected on the legacy split: Ridge 43.17, random forest 37.44, XGBoost 35.50-35.68
(histogram binning moves it by about 0.2 K between xgboost builds). Add
`--split random --seed 0` for the recommended protocol: XGBoost 22.88, random forest 25.77,
Ridge 28.93.

## 5. Recompute the split-draw table (about two seconds)

```
python -m scripts.split_draws
```

Expected: legacy `33.10 / 35.68 / -2.58`, split seed 0 `23.20 / 22.88 / +0.33`, seed 1
`25.26 / 26.04 / -0.78`, seed 2 `30.07 / 31.08 / -1.01` for GNN / XGBoost / their difference.
It reads the four archived reports and rewrites `reports/split_draws.json`. The two extra
random draws are archived as JSON only, not as weights; each is reproducible in about four
minutes with `--split random --split-seed {1,2} --seed 0`, which is slower than this check but
does not depend on any number being transcribed here.

## 6. Where each headline number comes from

| Claim | File | Field |
|---|---|---|
| 33.10 K validation-selected, legacy split | `reports/real_metrics_v05.json` | `test.mae` |
| 32.72 K best-of-three on test | `reports/real_metrics_v04.json` | `test.mae` |
| 23.20 / 24.89 K random split, seed 0 | `reports/real_metrics_random_s{0,1}.json` | `test.mae` |
| 25.26 / 30.07 K, split seeds 1 and 2 | `reports/real_metrics_random_split{1,2}.json` | `test.mae` |
| GNN minus XGBoost per draw | `reports/split_draws.json` | `draws[].gnn_minus_xgb` |
| Seed sd 1.10 / 0.68 K | `reports/seed_variance.json` | `corpora.*.test_mae.sd` |
| Bootstrap intervals | `reports/bootstrap_ci.json` | `v0_5`, `v0_4`, `v0_3` |
| XGBoost 35.50 / 22.88 K | `reports/baseline_classic.json`, `reports/baseline_random.json` | `models.xgboost.mae` |
| Composition vs sequence decomposition | `reports/seq_variance.json` | `EA`, `IP` |

## 7. Claims that are deliberately not made

These were in earlier versions and are withdrawn; if a review draft of yours cites them, it
is citing a superseded version.

1. "32.7 K MAE, 8.3% better than XGBoost." The headline is 33.10 K on the legacy split and
   23.20-30.07 K over three random draws. The GNN-XGBoost difference ranges from -2.58 K to
   +0.33 K across the four draws and changes sign, so no architecture advantage is claimed.
2. "Scaling the pretraining corpus degraded interval coverage." With three seeds the MAE
   difference is +0.08 +/- 1.66 K and the coverage shift is -2.9 points at sign-test
   p = 0.125: directional, not established.
3. "The chain channel was the largest module in copolymer EA/IP." Composition dominates;
   the ratio is about 3.8:1 (EA) and 4.0:1 (IP).

## 7. Known weaknesses, in the order a referee will raise them

1. **No CI.** The test suite is 12 smoke tests, not a full regression suite, and it is not
   run automatically. The repository deliberately contains no workflow file.
2. **Split protocol.** The archived headline uses a deterministic ordering that puts the two
   largest scaffold groups in training; the random ordering is reported alongside rather
   than replacing it, because replacing it would silently change every archived number.
3. **One draw is not the distribution of draws.** Three random orderings are reported, which
   is enough to show the 9.9 K spread and the sign instability, not enough to estimate the
   distribution. The two extra draws are archived as JSON, not as weights, so only the
   headline and seed-replication runs are re-derivable by `verify_artifacts.py`.
4. **Validation is small** (736-768 rows) and disagrees with test by up to 9 K inside one
   random split, so early stopping is noisy.
5. **No 3D structure, no molecular weight**, so Fox-Flory cannot be validated and
   hydrogen-bond-dominated polymers are systematically off.
6. **Label noise floor is tens of kelvin** (116 H-capped InChIKey clusters, median
   within-cluster spread 24 K), which caps what any model can claim on this table.

## 8. If something does not reproduce

Open an issue with: the command, the Python and torch versions, the first mismatching field
name, and `git rev-parse HEAD`. A mismatch at 1e-6 on CPU is usually a different BLAS or a
different xgboost build; a mismatch in the third decimal is a real problem and worth
reporting.
