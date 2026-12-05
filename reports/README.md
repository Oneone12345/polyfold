# Archived result artifacts

These JSON files are the primary evidence for the numbers in `README.md` and `DESIGN.md`. They are
committed so that claims can be checked without re-running training, and every field quoted in the
README is re-derived from a checkpoint by `scripts/verify_artifacts.py`.

Two conventions:

- `test.mae` is kelvin, on the split recorded in `data.split` of the same file. Never compare two files
  whose `data.split.order` differs without saying so.
- `provenance` records the command, the corpus and (where known) the commit. Empty `git_commit` means the
  run predates the version file, not that it was run outside the repository.

| File | Produced by | What it contains |
|---|---|---|
| `real_dataset_report.json` | `polyfold/realdata.py` | cleaning and legacy-split report: row counts, scaffold count, split sizes, Tg range |
| `real_metrics.json` | `polyfold/train_real.py` | v0.3 baseline: test MAE/RMSE/R-squared, per-region error, coverage |
| `real_metrics_pretrained.json` | same, `--init` | v0.3 + pretrained initialisation |
| `real_metrics_physics.json` | same, `--physics 0.3` | v0.3 + Fox-Flory prior, including the five-polymer refit |
| `real_metrics_v04.json` | same, both flags | v0.4: best of three on test (32.72 K), optimistic |
| `real_metrics_v05.json` | same, 100k pretraining | **v0.5, the validation-selected legacy result (33.10 K)** |
| `seed1_15k.json`, `seed2_15k.json`, `seed1_100k.json`, `seed2_100k.json` | same, `--seed {1,2}` | the seed replication behind result 4 |
| `seed_variance.json` | `scripts/seed_variance.py` | mean and sd over seeds for the corpus-scaling claim |
| `draw0.json` ... `draw9.json` | same, `--split random --split-seed d` | the ten balanced random draws (the headline distribution) |
| `draw0_init1.json`, `draw0_init2.json`, ... | same, `--seed {1,2}` | crossed initialisations on draws 0-2: run-to-run noise inside one draw |
| `draw0_100k.json` | same, `--init checkpoints/pretrained_100k.pt` | draw 0 with the 100k corpus: the one row that separates corpus from protocol |
| `baseline_draw0.json` ... `baseline_draw9.json` | `polyfold/baseline.py --split random --seed d` | median / Ridge / random forest / XGBoost on each draw |
| `baseline_classic.json` | `polyfold/baseline.py` | the same four baselines on the legacy split |
| `split_draws.json` | `scripts/split_draws.py` | GNN versus XGBoost per draw, with the CI on the mean, the sd and the gap |
| `label_noise.json` | `scripts/label_noise.py` | near-duplicate clusters in the source table and the within-cluster Tg spread |
| `bootstrap_ci.json` | `scripts/bootstrap_ci.py` | bootstrap interval on the legacy test rows |
| `seq_variance.json` | `scripts/seq_variance.py` | composition versus sequence-architecture decomposition on the copolymer table |
| `calibration_binned.json` | `polyfold/eval_calibration.py` | global vs value-binned vs similarity-binned conformal, coverage and width |
| `retrain_log.txt` | `scripts/run_draws.py` | the console output of the replication run, kept as provenance |

Not archived: the preprocessed tensors and the PI1M corpus (62.8 MB, downloaded and SHA-256 checked by
`scripts/reproduce.py`). Checkpoints for the ten draws and the six crossed runs are committed under
`checkpoints/`; the legacy and seed checkpoints have been there since v0.5.

Removed in v0.10.0: `real_metrics_random_s0.json`, `real_metrics_random_s1.json`, `baseline_random.json`,
`real_metrics_random_split{1,2}.json`, `baseline_random_split{1,2}.json`. They were produced by the
pre-repair splitter (see `docs/audit_v0.10.md`) and cannot be reproduced by the committed code.
