# Archived result artifacts

These JSON files are the primary evidence for the numbers in `README.md` and `DESIGN.md`. They are
committed so that claims can be checked without re-running training.

| File | Produced by | What it contains |
|---|---|---|
| `real_dataset_report.json` | `polyfold/realdata.py` | cleaning and split report: row counts, scaffold count, split sizes, Tg range |
| `real_metrics.json` | `polyfold/train_real.py` | v0.3 baseline: test MAE/RMSE/R-squared, per-region error, coverage |
| `real_metrics_pretrained.json` | same, `--init` | v0.3 + pretrained initialisation |
| `real_metrics_physics.json` | same, `--physics 0.3` | v0.3 + Fox-Flory prior, including the five-polymer refit |
| `real_metrics_v04.json` | same, both flags | v0.4: best of three on test (32.72 K), optimistic |
| `real_metrics_v05.json` | same, 100k pretraining | **v0.5, the validation-selected result (33.10 K)** |
| `seed_variance.json` | `scripts/seed_variance.py` | mean and sd over seeds for the corpus-scaling claim |
| `real_metrics_random_s0.json` | same, `--split random --split-seed 0` | recommended protocol, seed 0: 23.20 K |
| `real_metrics_random_s1.json` | same, `--seed 1` | same split, second initialisation: 24.89 K |
| `baseline_random.json` | `polyfold/baseline.py --split random` | baseline comparison on the recommended split (XGBoost 22.88 K) |
| `real_metrics_random_split1.json` | same, `--split random --split-seed 1` | second split draw: 25.26 K |
| `real_metrics_random_split2.json` | same, `--split random --split-seed 2` | third split draw: 30.07 K |
| `baseline_random_split1.json` | `polyfold/baseline.py --split random --seed 1` | XGBoost 26.04 K on the same draw |
| `baseline_random_split2.json` | same, `--seed 2` | XGBoost 31.08 K on the same draw |
| `split_draws.json` | `scripts/split_draws.py` | GNN versus XGBoost across the four draws; the 9.9 K spread |
| `baseline_classic.json` | `polyfold/baseline.py` | median / Ridge / random forest / XGBoost, and the GNN number read from `real_metrics_v04.json` |
| `calibration_binned.json` | `polyfold/eval_calibration.py` | global vs value-binned vs similarity-binned conformal, coverage and width |
| `ood_analysis.json` | `polyfold/ood.py` | error by Tanimoto similarity bin |
| `ood_calibration.json` | `polyfold/ood.py` | similarity-tier conditional calibration |
| `copo_metrics.json` | `polyfold/copo.py` | copolymer EA/IP: full and 15k, with_chain and no_chain, per sequence type |
| `seq_variance.json` | `scripts/seq_variance.py` | variance decomposition separating composition from sequence type |
| `ablation.json` | `polyfold/ablate.py` | synthetic-data ablation; **pipeline sanity check only** |
| `pretrain.json` | `polyfold/pretrain.py` | masked-atom objective: accuracy and loss |
| `bootstrap_ci.json` | `scripts/bootstrap_ci.py` | 95% CI for test MAE of v0.3 / v0.4 / v0.5 |

## Checkpoint to report mapping

Needed for `scripts/verify_artifacts.py`, and easy to get wrong: `checkpoints/model.pt` is the
**synthetic-data** model (it scores ~140 K MAE on real data), not the v0.3 real model.

| Checkpoint | Report | Calibration |
|---|---|---|
| `model_real.pt` | `real_metrics.json` (v0.3, 34.80 K) | `calibration_real.json` |
| `model_real_pt.pt` | `real_metrics_pretrained.json` (32.82 K) | `calibration_real_pt.json` |
| `model_real_phys.pt` | `real_metrics_physics.json` (34.14 K) | `calibration_real_phys.json` |
| `model_v04.pt` | `real_metrics_v04.json` (32.72 K, test-selected) | `calibration_v04.json` |
| `model_v05.pt` | `real_metrics_v05.json` (33.10 K, headline) | `calibration_v05.json` |
| `seed{1,2}_{15k,100k}.pt` | `seed{1,2}_{15k,100k}.json` | same recipe, different weight-init seed |
| `model_random_s{0,1}.pt` | `real_metrics_random_s{0,1}.json` (23.20 / 24.89 K) | `calibration_random_s{0,1}.json` |

The weights for split seeds 1 and 2 (`real_metrics_random_split{1,2}.json`) are **not** committed; those
two draws are reproducible in about four minutes each with the documented command, and the reports carry
the numbers they produced. `verify_artifacts.py` therefore covers seven checkpoints, not nine.

`*_log.txt` files are raw console captures and are git-ignored, not committed.

## Two disclosures about these files

1. **Labels were translated, values were not.** Non-ASCII keys inside `real_metrics_v04.json`,
   `real_metrics_v05.json`, `real_metrics_physics.json` (the `fox_flory` polymer names) and the `desc`
   fields of `ablation.json` were rewritten in English during the 2026-12-05 repository pass. No numeric
   value was edited. This is disclosed because editing an archival artifact is bad practice even when it
   is cosmetic: the file is no longer the untouched output of a run.

   The missing half of the contract is now provided by `scripts/verify_artifacts.py`, which recomputes
   MAE, RMSE, R2, median baseline, coverage, parameter count and per-region error from each archived
   checkpoint and fails if anything drifts. As of 2026-12-05 all seven checkpoints (five legacy, two
   random-split) reproduce their JSON exactly at 1e-6 tolerance.

   `baseline_classic.json` was regenerated by re-running the script after the hard-coded GNN MAE was
   removed. Re-running it again on 2026-12-05 gives Ridge 43.17 and RF 37.44 (identical) but **XGBoost
   35.50 instead of 35.68**: histogram binning shifts by ~0.2 K between xgboost builds, which is why the
   README now quotes the GNN-vs-XGBoost gap as a range (-7.8% to -8.3%) and `requirements.txt` is pinned.

2. **The archived headline `real_metrics_v0{3,4,5}.json` were produced with the `legacy` split order**, i.e.
   the deterministic scaffold ordering described in `DESIGN.md` section 14.1, in which the two largest
   scaffold groups land entirely in training. They are reproducible (that is why `legacy` remains the
   default) but they are not the correct protocol. The recommended random ordering is archived alongside
   (`real_metrics_random*.json`, three draws), because replacing the legacy numbers outright would silently
   change every figure in every earlier document.
