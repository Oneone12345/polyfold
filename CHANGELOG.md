# Changelog

Numbers quoted here are the archived ones; every row is reproducible from a committed report.

## v0.10.0 - 2026-12-06

The release that answers the v0.9.0 review. It changes one result, not just the prose: the random split
was repaired, so the two random-draw checkpoints of v0.9.0 could not be carried forward.

### Fixed

- `scaffold_split(order="random")` filled the test set greedily with no tolerance band and no re-draw.
  Seed 2 produced a 164-row (2.2%) test set. It now packs whole scaffold groups towards a 10% target with
  a 10% band; test fractions are 0.100-0.101 for seeds 0-9, and the regression test asserts no scaffold
  overlap, row conservation and the 8-12% band over ten seeds on the real table.
- `scripts/split_draws.py` took the range over a mixture of protocols (legacy 100k minus random 15k) and
  reported it as a draw effect. It now reports the ten random draws as the distribution, with a t-based CI
  on the mean, a chi-square CI on the sd, a sign test on the GNN-XGBoost gap, and the legacy and 100k rows
  as separate contrasts.
- `scripts/verify_artifacts.py` returned 0 when some checkpoints were missing. It now returns 2 unless
  `--allow-partial` is passed, and it covers all 26 archived checkpoints (5 legacy, 4 seed, 10 draws,
  6 crossed initialisations, 1 corpus control), not only the legacy ones.
- `polyfold/baseline.py` defaulted `--gnn-report` to the test-selected v0.4 report; with `--split random`
  it also compared a random-split tree to a legacy-split GNN. The default is now v0.5, and the pairing is
  checked.
- `polyfold/predict.py` defaulted to `model_v04.pt`, the checkpoint selected on the test set. Default is
  now `model_v05.pt`.
- `reports/real_dataset_report.json` was a random-seed-2 report while the README described the legacy
  split. Regenerated for the legacy split.

### Added

- `scripts/run_draws.py`: one command for the whole replication (10 draws, 6 crossed initialisations,
  1 corpus control, 10 baseline runs).
- `scripts/label_noise.py` -> `reports/label_noise.json`: the near-duplicate label-noise bound that was
  previously quoted from memory.
- `docs/audit_v0.10.md`: what the review found, what was wrong, and the breaking change below.
- `CHANGELOG.md` (this file).

### Changed

- Headline updated to the ten-draw distribution; the "9.9 K draw spread" claim is withdrawn (it mixed two
  protocols).
- Weakness list in `docs/reviewer_guide.md` reordered by how much of the test error each item explains,
  with label noise first.
- All versions of the metadata files bumped to 0.10.0 (`CITATION.cff`, `.zenodo.json`, `pyproject.toml`).

### Removed

- `checkpoints/model_random_s0.pt`, `checkpoints/model_random_s1.pt` and their reports and calibration
  sidecars. They were trained on the pre-repair splitter and cannot reproduce their own numbers under the
  committed code (19.58 K and 22.17 K against the archived 23.20 K and 24.89 K).

## v0.9.0 - 2026-12-05

- Split-draw replication added (three random draws), plus the reviewer guide.
- Result 4 restated: pretraining 6.7x did not move downstream MAE; the interval claim weakened to a
  direction consistent in three of three runs.

## v0.8.0 - 2026-12-05

- Two-protocol results separated; the legacy ordering disclosed as a defect.
- Bootstrap intervals added for the headline models.

## v0.6.x - 2026-12-05

- Audit corrections: withdrawn claims marked, `scripts/verify_artifacts.py` added, non-ASCII keys in
  archived JSON translated to English with the change recorded.

## v0.5.0 - 2026-12-04

- First archived release (concept DOI 10.5281/zenodo.24860457).
