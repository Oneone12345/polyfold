# PolyFold

[![DOI](https://zenodo.org/badge/github/1484480416.svg)](https://doi.org/10.5281/zenodo.24860457)

**A negative-results-driven study of whether AlphaFold2's methodology transfers to polymers.**

Archived on Zenodo. The concept DOI [10.5281/zenodo.24860457](https://doi.org/10.5281/zenodo.24860457)
always resolves to the latest archived release, so cite that one; per-version DOIs are listed under
[Releases](https://github.com/Oneone12345/polyfold/releases) (v0.6.0 is
[10.5281/zenodo.24861914](https://doi.org/10.5281/zenodo.24861914)). The 2026-12-05 audit corrections
are in v0.6.0 onward and are documented in [docs/audit_2026-12-05.md](docs/audit_2026-12-05.md).

What this repository contains: a reproducible glass-transition-temperature baseline, two solid negative
results and one downgraded diagnosis, and an evaluation protocol strict enough to contradict its own
headline numbers.

> **This is not a state-of-the-art model and not a new architecture.** Every component existed by 2020
> (message passing [5], conditioning vectors, Gaussian NLL, conformal prediction [7]). The contribution
> is the experimental design and the negative results.

---

## Where this sits in the literature

Two works should be read before anything here is read as new [1,2], and both of them report numbers this
repository does not beat.

- **Han et al.** [1], *Polymers* 2026, 18(19), 2445, compares random, scaffold, curator-class and
  property-range holdouts on the same 7,367 rows. A histogram gradient booster reaches **28.5 K MAE** on
  their scaffold holdout, and their split-conformal coverage falls from 0.899 (random) to 0.683 / 0.214
  (class / property holdout). **28.5 K is 4.2 K better than this repository's headline 32.72 K.**
- **PolyMetriX** [2] (Kunchapu & Jablonka, *npj Comput. Mater.* 2025) built and curated the same 7,367-row
  Tg set, and documents both the median-of-sources deduplication and the irreducible label noise that
  survives it.

Three consequences are accepted rather than argued away:

1. **32.72 K is not the best number on this dataset, and is not claimed to be.** It is this
   implementation's number under this protocol. A tree model with better features from the same group of
   authors is 4.2 K better at the same kind of holdout [1].
2. Three findings below (scaffold holdout being much harder than random, conformal coverage degrading
   under shift, similarity being a weak error predictor) are **replications** of Han et al. [1], not
   discoveries. The pretraining-scaling result, the composition-versus-sequence decomposition and the
   end-to-end reproducible pipeline are what this repository adds.
3. The two protocols are **not numerically comparable**: different scaffold grouping, features and model
   families. No table below should be placed next to their 28.5 K without that caveat.

---

## Results (scaffold hold-out [6], zero scaffold overlap between train and test)

| Model | Test MAE | RMSE | R-squared |
|---|---|---|---|
| Training-set median (dumb baseline) | 115.99 K | - | - |
| Ridge + Morgan fingerprints | 43.17 K | 57.44 K | 0.6003 |
| Random forest (500 trees) | 37.44 K | 51.11 K | 0.6835 |
| **XGBoost (2,058 features)** | **35.68 K** | 49.45 K | 0.7038 |
| **PolyFold GNN (157k parameters)** | **32.72 K** | **47.66 K** | **0.7249** |

The GNN's bootstrap 95% CI is **[30.32, 35.35]** (10,000 resamples over test rows,
`scripts/bootstrap_ci.py` -> `reports/bootstrap_ci.json`), whose upper bound touches XGBoost's 35.68 K.
Re-running the tree baselines on 2026-12-05 gives **35.50 K** for XGBoost, so the gap is **-7.8% to
-8.3% depending on the xgboost build** (histogram binning moves it by 0.2 K). The honest statement is
**marginally better than XGBoost**, not a stable lead. The 115.99 K median
baseline is not a fair reference either: it measures the 106.5 K gap between the train and test Tg
medians, which any model beats.

High-temperature region (Tg > 550 K): 41.44 K, versus 48.21 K for the v0.3 baseline.

### The strongest prior number on the same records

| Work | Hold-out | Model | Test MAE |
|---|---|---|---|
| Han et al. 2026 [1] | scaffold, their grouping | histogram gradient boosting | **28.5 K** |
| PolyFold v0.4 (this repo) | scaffold, deterministic `legacy` grouping | port-closed GNN, 157k parameters | 32.72 K (95% CI 30.32-35.35) |

Han et al. are **4.2 K better** on the same 7,367 records, with the more thoroughly cross-checked protocol:
four hold-out types and split-conformal coverage reported for each. **This repository does not claim the
best Tg model, and that row is not a like-for-like benchmark**: different scaffold grouping, different
features, different model families. The number is printed here so that no reader has to discover it
elsewhere and conclude it was hidden.

---

## Five attempted negative results: two solid, one downgraded, two sanity checks

The rating matters more than the count. Result 4 (pretraining scaling) and result 5 (no molecular weight
in accessible data) survive scrutiny. Result 3 was an observation that turned out to be a split artefact
and is reported as such. Results 1 and 2 come from synthetic data whose labels are a formula, so they are
pipeline checks. Presenting all five as equal weight would be exactly the inflation this repository is
criticising.

### 1. AlphaFold2's recycling does nothing for polymers (+0.1%)

Recycling refines a structure through an iteratively convergent intermediate state. Tg is a one-step
mapping with no intermediate to refine. Removing it changes MAE by 0.1%.

*Strength of evidence*: the argument from task structure is sound and needs no experiment. The experiment
itself ran on synthetic data whose labels are a formula, with 150 test rows and a confounded loss
structure. Treat the number as a pipeline sanity check, not evidence. See `polyfold/ablate.py`.

### 2. The MSA, AF2's strongest information source, simply does not exist

Most of AF2's signal comes from evolutionary homologues. Synthetic polymers have no evolutionary history
and no homologue database. This is not "a bit worse"; the entire information channel is absent.

### 3. Conformal coverage does not hold under scaffold extrapolation - but the cause is the split

Nominal 95% -> actual 92.0% on the headline model (v0.4, single global quantile), which is the same
direction Han et al. report with a larger effect on class and property hold-outs (0.683 / 0.214) [1].
The three-way comparison below, however, was archived on the **v0.3 model (34.80 K)** in
`reports/calibration_binned.json` and `reports/ood_calibration.json`; the v0.4 coverage figures are in
`reports/real_metrics_v04.json`.

| Calibration (v0.3 model) | 68% coverage | 95% coverage | 95% width |
|---|---|---|---|
| single global quantile | 61.0% | 92.5% | 86.6 K |
| binned by predicted value | 58.8% | 91.2% | 81.2 K |
| binned by similarity | 61.5% | 92.4% | 91.2 K |

Binning did not help. A random-bisection test on the residuals gives an observed q95 ratio of **1.206**
against a null 95% interval of **[0.859, 1.173]**, p = **0.019**: marginally significant, and its
magnitude is explainable by the two slices being chemically different. **This is an artefact of a
deterministic split, not a collapse of the mathematical guarantee.** `scaffold_split(order="random")`
addresses it.

### 4. Pretraining corpus scaled 6.7x, downstream did not move - and intervals got worse

| Pretraining corpus | Masked accuracy | Downstream MAE | 68% coverage | 95% coverage |
|---|---|---|---|---|
| 14,884 rows | 92.1% | **32.82 K** | 59.0% | - |
| 100,000 rows | **93.7%** | 33.10 K | **57.2%** | **87.6%** |
| v0.4 (both modules) | - | **32.72 K** | 63.2% | 92.0% |

Pretraining accuracy rose 1.6 points while the downstream task did not improve, and 95% coverage fell to
87.6%, the worst of any configuration. **Pretraining loss cannot be used for model selection**: it
measures "guess the element" and is not monotone in "predict Tg". The stronger reading is that scaling
the corpus was not merely useless but harmful to interval quality.

### 5. No accessible public Tg dataset carries molecular weight

PolyInfo, PolyMetriX, PolyBench26 and several paper datasets were checked: none of the copies this
project can legally access includes Mn. The accurate claim is that four accessible sources lack the
field, not that the field lacks the data - PolyInfo's full database requires a subscription.

Consequence: Fox-Flory cannot be validated on public data [4]. This explains why everyone reports plateau
Tg values, and why oligomer behaviour is a blank spot.

---

## One positive result, stated precisely

On the copolymer table (42,966 rows, split by monomer pair), conditioning the model on composition and
sequence architecture reduces EA MAE from 0.1429 to **0.0429 eV** and IP MAE from 0.1364 to **0.0303 eV**
(+233% / +350% when removed).

**But that ablation removes composition and sequence type together.** A variance decomposition of the
same DFT table (`scripts/seq_variance.py`, report in `docs/sequence_effect_variance.md`) separates them:

| Quantity (EA) | Value |
|---|---|
| variance explained by the monomer pair | 98.2% |
| variance explained by sequence type (1:1, three types) | 1.8% |
| variance explained by composition (0.25-0.75) | 7.9% |
| MAE removed by knowing composition | 0.0873 eV |
| MAE removed by knowing sequence type | 0.0228 eV |
| ratio | **3.8 : 1** |

So roughly **four fifths of the degradation is composition and one fifth is sequence type**. The correct
claim is: **composition ratio is the first factor; sequence architecture is the second, at about a
quarter of the size.** The previous "chain-level condition is the largest module" headline was an
artefact of the ablation design.

A second, checkable finding: on EA the model reaches 0.0429 eV while an oracle that knows the exact pair
and composition but is blind to sequence reaches 0.0387 eV, so the sequence channel is contributing at
most a few thousandths of an eV. On IP the model reaches 0.0303 eV, below that oracle's 0.0376 eV.
Same architecture, same training: the channel is working for IP and not for EA.

---

## Quick start

```bash
python -m venv .venv && .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# full pipeline (pretraining + physics prior, ~25 min on CPU)
python -m scripts.reproduce

# skip pretraining, ~8 min
python -m scripts.reproduce --fast

# correctness-first protocol: group-shuffled split (numbers will differ)
python -m scripts.reproduce --split random
```

`reproduce` writes `checkpoints/model_reproduced.pt` and `reports/*_reproduced.json`, so the archived
artifacts are never overwritten by a re-run. On Windows, if the tree baselines abort with an access
violation (`0xC0000005`), the OpenMP runtimes of numpy / scikit-learn / xgboost are colliding: set
`OMP_NUM_THREADS=2` first. It does not change the numbers.

Single-molecule inference:

```bash
python -m polyfold.predict --smiles "*CC(c1ccccc1)*"          # polystyrene
python -m polyfold.predict --smiles "*CC(c1ccccc1)*" --n 30   # degree of polymerisation 30
```

Output (regenerated 2026-12-05 with `checkpoints/model_v04.pt`; the previous block in this README was
produced with an older calibration file and could not be reproduced):

```
repeat unit: *CC(c1ccccc1)*   degree of polymerisation: not provided (normal for real data)
  Tg   =   376.5 K ( 103.3 C)   sigma_raw=16.8 -> sigma_cal=27.4
         68%: [349, 404]   95%: [306, 447]
```

**Read 103.3 C as an in-distribution check, not a generalisation result.** All 703 training rows sharing
the polystyrene scaffold are in the training set (median 347 K, range 181-603 K), and PS's Fox-Flory
points are used as supervision at every batch. See DESIGN.md section 13.1.

---

## Project structure

```
polyfold/
  chem.py              SMILES -> periodic graph (port closure), 34-d atom features
  data.py              condition vector (with a mask bit for missing n), synthetic generator
  model.py             port-closed GNN + recycling + Gaussian uncertainty head
  realdata.py          cleaning / deduplication / Murcko scaffold split (legacy or random) [6]
  train_real.py        real-data training (pretrained init, physics prior, split/seed control)
  pretrain.py          masked-atom self-supervised pretraining
  foxflory.py          Fox-Flory prior (literature constants [4,9], not fabricated labels)
  copo.py              copolymer chain-level model (chain_mode: both/comp/type/none)
  baseline.py          classical baselines (Ridge / RF / XGBoost), reads the GNN number from a report
  eval_calibration.py  global vs value-binned vs similarity-binned conformal, all reported
  ood.py               similarity-error diagnostics and similarity-tier calibration
  predict.py           command-line inference
  train.py             synthetic-data training and the four validation experiments
  ablate.py            synthetic-data ablation (pipeline sanity check only)

scripts/
  reproduce.py         one-command reproduction with SHA-256 verification (writes *_reproduced artifacts)
  seq_variance.py      variance decomposition of the copolymer DFT table
  bootstrap_ci.py      bootstrap CI for test MAE (source of the interval quoted above)
  verify_artifacts.py  re-derives every archived metric from its checkpoint and fails on any drift

docs/
  sequence_effect_variance.md    what the +233% actually measures

reports/               archived result artifacts (JSON), see reports/README.md
tests/                 smoke tests
```

Design rationale and every measured number: [DESIGN.md](DESIGN.md).

---

## Data

| Data | Rows | Source |
|---|---|---|
| Experimental Tg | 7,367 | [PolyBench26](https://github.com/rlearsch/PolymerBenchmark2026) (original: PolyMetriX) |
| Copolymer EA/IP | 42,966 | same |
| Unlabelled p-SMILES | 995,799 | [PI1M](https://github.com/RUIMINMA1996/PI1M) (MIT) |

Data is not committed (size). `scripts/reproduce.py` downloads it and verifies SHA-256 against the copies
used for the reported numbers; details in [data/README.md](data/README.md).

If you use this data, cite the original works:

- PolyMetriX [2]: the curated Tg table is distributed under **CC-BY-4.0** (code under MIT); this
  repository redistributes none of it and downloads it at run time.
- PI1M [3]: code MIT.
- Fox-Flory constants [4,9]: poly(Sty), poly(MMA), poly(tBA) are taken from Fig. 7 of [9]; the PVAc and
  PLLA constants are lower-confidence secondary values and are used only as a weak regulariser.
- The split protocol and the curated table follow PolymerBenchmark2026 [8].

---

## Limitations (stated up front, not buried)

1. **No new method.** The architecture is a standard GNN; the contribution is experimental design.
2. **The numbers are not comparable to the literature.** 32.72 K is scaffold extrapolation on a
   deterministic split; most older 25-31 K results are random splits. The one directly comparable number,
   from Han et al. (2026) on the same records, is 28.5 K for a tree model, i.e. better than this model [1].
3. **The archived numbers use a deterministic split.** `legacy` ordering puts all 1,005 acyclic polymers
   and all 703 rows of the benzene scaffold into training, so the test set contains no acyclic-backbone
   polymer, and train/test Tg medians differ by 106.5 K. `--split random` is the correct protocol; it
   yields 5,894 / 768 / 705 with a test median of 458.2 K.
4. **The high-Tg region is still poor** (41 K), because training data above 550 K is sparse (619 rows).
5. **No 3D conformations**, so hydrogen-bond and dipole dominated systems (PMMA, nylon) are systematically
   off.
6. **Single-seed experiments.** Differences of 0.3 K should be read as noise.
7. **The physical prior is an expressiveness patch, not a knowledge source.** Its Fox-Flory recovery is a
   memory check on five polymers whose curves were fed in during training.
8. **The headline configuration was chosen on the test set.** Three configs were tried; v0.4 has the best
   test MAE (32.72) but v0.5 has the better validation MAE (28.64 vs 30.54). Selecting on validation would
   have picked the worse model, so 32.72 carries a selection optimism of roughly 0.2-0.4 K.
9. **"duplicates: 0" means exact-SMILES duplicates only.** Re-normalising by the H-capped InChIKey skeleton
   shows 116 clusters / 264 rows that are the same polymer written differently, with a median within-cluster
   Tg spread of 24 K. The label noise floor is therefore tens of kelvin, not zero, which is consistent with
   PolyMetriX's own analysis of the same table [2].
10. **Archived JSON artifacts are not byte-identical to their producing run.** Non-ASCII keys were
    translated to English on 2026-12-05; no numeric value changed, and `scripts/verify_artifacts.py`
    re-derives every reported metric from its checkpoint to prove it (5/5 checkpoints reproduce exactly).

A full list of corrected claims and fixed defects is in [DESIGN.md section 14](DESIGN.md).

---

## References

Numbers in brackets above refer to this list. Bibliographic fields were checked against the publisher's
Crossref record on 2026-12-05 for [1]-[6]; [7] is a preprint, [8] is software, and [9] is a page reference.

**[1]** Han, D. et al. What random splits measure in polymer glass-transition prediction. *Polymers*
**2026**, 18(19), 2445. doi:[10.3390/polym18192445](https://doi.org/10.3390/polym18192445). Same 7,367
records; scaffold-holdout MAE 28.5 K; split-conformal coverage 0.899 -> 0.683 / 0.214. **The strongest
directly comparable number, and better than this repository's 32.72 K.**

**[2]** Kunchapu, S.; Jablonka, K. M. PolyMetriX: an ecosystem for digital polymer chemistry. *npj Comput.
Mater.* **2025**. doi:[10.1038/s41524-025-01823-y](https://doi.org/10.1038/s41524-025-01823-y). Source of
the curated 7,367-row Tg table (CC-BY-4.0), and of the deduplication and label-noise analysis cited above.

**[3]** Ma, R.; Luo, T. PI1M: a benchmark database for polymer informatics. *J. Chem. Inf. Model.*
**2020**, 60, 4684-4690. doi:[10.1021/acs.jcim.0c00726](https://doi.org/10.1021/acs.jcim.0c00726).
995,799 unlabelled p-SMILES used for pretraining.

**[4]** Fox, T. G.; Flory, P. J. Second-order transition temperatures and related properties of
polystyrene. I. Influence of molecular weight. *J. Appl. Phys.* **1950**, 21, 581-591.
doi:[10.1063/1.1699711](https://doi.org/10.1063/1.1699711). The relation that cannot be parameterised on
public data (result 5).

**[5]** Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. *Nature* **2021**,
596, 583-589. doi:[10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2). Source of the
recycling, MSA and evoformer components whose transfer is tested here.

**[6]** Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular frameworks. *J. Med.
Chem.* **1996**, 39, 2887-2893. doi:[10.1021/jm9602928](https://doi.org/10.1021/jm9602928). Definition of
the scaffold used for the hold-out.

**[7]** Angelopoulos, A. N.; Bates, S. A gentle introduction to conformal prediction and distribution-free
uncertainty quantification. arXiv:2107.07511, **2021**.

**[8]** PolymerBenchmark2026. https://github.com/rlearsch/PolymerBenchmark2026 (MIT). Split protocol and
the curated table this repository starts from.

**[9]** Fox-Flory constants as printed in *Polym. Chem.* **2026**, 17(38), 4135, Fig. 7. Page reference
only; no DOI is quoted because none was verified.

---

## License

Code under MIT. Data follows the licences of the original sources, enumerated in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
