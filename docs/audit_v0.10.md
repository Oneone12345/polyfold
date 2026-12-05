# Audit and response to the v0.9.0 review (2026-12-06)

An independent reader reviewed v0.9.0 and produced a line-by-line report plus the command log behind it.
This file records what was wrong, what was changed, and what the change invalidated. It is written to be
read next to `docs/reviewer_guide.md`.

Sentence-level corrections of the v0.5 audit are in `docs/audit_2026-12-05.md`; this file covers the
v0.9.0 -> v0.10.0 round only.

## 1. Claims that were wrong, and what happened to them

| Claim in v0.9.0 | What the check found | Cause | Status in v0.10.0 |
|---|---|---|---|
| "9.90 K spread across split draws" | Three random draws span 23.20-30.07 K, i.e. **6.86 K**. The 9.90 K figure was 33.10 (legacy split, 100k corpus) minus 23.20 (random split, 15k corpus): two changes at once | `scripts/split_draws.py` took the range over every comparable row, legacy included | Script rewritten to treat the ten random draws as the distribution; the legacy row is reported separately as a protocol contrast |
| Split seed 1: "736 rows / 367 scaffolds" | 736 rows / **420** scaffolds | Numbers typed by hand into `README.md` | Read from `reports/draw*.json`; the table is now generated from the artifacts |
| Split seed 2: "731 rows / 386 scaffolds" | **164 rows / 110 scaffolds** | Greedy group filling had no tolerance band and no re-draw, so one large scaffold group could swallow the test budget | `scaffold_split(order="random")` rewritten: target-size bin packing with a 10% band; test fraction is 0.100-0.101 for seeds 0-9 |
| "The interval quality runs opposite to accuracy" | v0.4: 32.72 K, 92.0% coverage; v0.5: 33.10 K, 87.6% coverage. v0.4 is better on both axes | Sentence generalised from a two-point comparison that pointed the other way | Deleted. What survives is the narrower statement in result 4: 95% coverage was lower in all three 100k runs than in all three 14.9k runs |
| "2.58 K better than XGBoost (33.10 vs 35.50)" | 33.10 - 35.50 = **2.40 K**; 2.58 K was against the 35.68 K archived value | Two XGBoost numbers in circulation, one used with the other's label | Both numbers stated where they are used, with the split they belong to |
| "same features, same budget" for the random-split runs | The random draws start from `pretrained.pt` (14,884 rows); the legacy headline starts from `pretrained_100k.pt` (100,000 rows) | The 100k corpus was added after the random runs and the sentence was not revisited | Fixed by running one 100k random draw (`reports/draw0_100k.json`), which isolates corpus from protocol |
| "the weights are archived as JSON, not as checkpoints" | The checkpoints for the two random draws were never pushed, but four seed checkpoints were, and the verifier did not cover them | Verifier was written before those runs | All random-draw checkpoints are now archived and covered by `scripts/verify_artifacts.py` |
| `verify_artifacts.py` "returns 2 when nothing verifies" | It returned 0 when *some* checkpoints were missing | Condition tested `verified == 0` only | Returns 2 on any skip unless `--allow-partial` is passed |
| `polyfold/baseline.py` default `--gnn-report` | Pointed at `real_metrics_v04.json` (the test-selected model), so the comparison printed -8.3% against a withdrawn number; with `--split random` it compared a random-split tree to a legacy-split GNN (+43%) | Default left behind by the v0.5 change | Default is `reports/real_metrics_v05.json`; `--split random` refuses to pair with a legacy report |
| `polyfold/predict.py` default checkpoint | `model_v04.pt`, chosen on the test set | Same | Default is `model_v05.pt` |
| Reviewer guide had two sections numbered 7 | A section was inserted without renumbering | Editing | Guide restructured; section numbers are unique and the checks are ordered by what they can refute |
| The GNN-XGBoost gap "changes sign" | Mean gap -1.01 K, 95% CI [-2.92, +0.90], 3 of 4 negative, sign test p = 0.625. That is "indistinguishable from zero", not "alternating" | Four points described as a pattern | Reworded: no ranking is supported at this sample size. Ten draws are now reported, with the CI |
| Weakness list ordered by reviewer questions | The largest error source (label noise and missing degree of polymerisation in the source table) was listed fifth | Order followed the review, not the physics | Reordered by how much of the error each explains |

## 2. Two points where the review was wrong

1. **"Weights are in the repository but the text says they are not."** The two random-draw checkpoints
   (`model_random_s0.pt`, `model_random_s1.pt`) were never in the repository or the Zenodo archive; the
   upload failed at the size limit and the text said so. The reviewer was reading the local working
   directory. The part of the criticism that stands is the second half: four seed checkpoints *were*
   archived and were *not* covered by the verifier. That is fixed.
2. **The review treats the 24 K label-noise figure as measured.** It is an estimate from near-duplicate
   groups in the source table, computed once in the v0.5 audit and never archived. There is now a script
   and an artifact (`scripts/label_noise.py` -> `reports/label_noise.json`): 115 H-capped InChIKey
   skeletons contain more than one row, 252 rows in total (3.4% of the table), median within-cluster Tg
   spread 23 K, mean 38 K, p90 79 K. The count differs by one cluster from the v0.5 text because the key
   is now computed on the H-capped graph rather than on the raw repeat unit; the conclusion does not
   change. It remains an upper bound, not a noise measurement, because the table has no molecular weight.

## 3. Breaking change: the random split changed, so two checkpoints died

`model_random_s0.pt` and `model_random_s1.pt` were trained on the old greedy split, which no longer
exists in the code. Re-running them under the repaired splitter gives 19.58 K and 22.17 K against the
archived 23.20 K and 24.89 K: the weights reproduce their reports only under the split they were trained
on, and that split is the bug being fixed. Both checkpoints, their reports and their calibration
sidecars were therefore deleted rather than kept as unreproducible artifacts.

Everything in the random-split table is now produced by one script (`scripts/run_draws.py`) from one
splitter, so a reader can regenerate any row.

## 4. What this round does not fix

- The model is still a small message-passing network with a hand-written physics term. Nothing here is a
  new architecture, and the paper-scale claim remains negative.
- Label noise is now measured, not removed. The recommended fix - conditioning on degree of
  polymerisation - needs data that no public table carries (result 5).
- Ten draws bound the draw-to-draw spread better than three, but ten is still a small sample: the 95% CI
  on the sd is wide, and is reported as such.
- The archive stores JSON plus checkpoints; it does not store the preprocessed tensors. Regeneration
  requires the committed CSV files and the pinned environment in `requirements.txt`.
