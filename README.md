# PolyFold

[![DOI](https://zenodo.org/badge/github/1484480416.svg)](https://doi.org/10.5281/zenodo.24860458)

**A negative-results-driven study of whether AlphaFold2's methodology transfers to polymers.**

Archived release v0.5.0: this version [10.5281/zenodo.24860458](https://doi.org/10.5281/zenodo.24860458);
all versions [10.5281/zenodo.24860457](https://doi.org/10.5281/zenodo.24860457).

What this repository contains: a reproducible glass-transition-temperature baseline, five negative
results, and an evaluation protocol strict enough to contradict its own headline numbers.

> **This is not a state-of-the-art model and not a new architecture.** Every component existed by 2020
> (message passing, conditioning vectors, Gaussian NLL, conformal prediction). The contribution is the
> experimental design and the negative results.

---

## Results (scaffold hold-out, zero scaffold overlap between train and test)

| Model | Test MAE | RMSE | R-squared |
|---|---|---|---|
| Training-set median (dumb baseline) | 115.99 K | - | - |
| Ridge + Morgan fingerprints | 43.17 K | 57.44 K | 0.6003 |
| Random forest (500 trees) | 37.44 K | 51.11 K | 0.6835 |
| **XGBoost (2,058 features)** | **35.68 K** | 49.45 K | 0.7038 |
| **PolyFold GNN (157k parameters)** | **32.72 K** | **47.66 K** | **0.7249** |

The GNN's bootstrap 95% CI is **[30.30, 35.37]**, whose upper bound touches XGBoost's 35.68 K. The honest
statement is therefore **marginally better than XGBoost (-8.3%)**, not a stable lead. The 115.99 K median
baseline is not a fair reference either: it measures the 106.5 K gap between the train and test Tg
medians, which any model beats.

High-temperature region (Tg > 550 K): 41.44 K, versus 48.21 K for the v0.3 baseline.

---

## Five negative results (the main output)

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

Nominal 95% -> actual 92.0%. Three schemes were tried:

| Calibration | 68% coverage | 95% coverage | 95% width |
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

Consequence: Fox-Flory cannot be validated on public data. This explains why everyone reports plateau Tg
values, and why oligomer behaviour is a blank spot.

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

Single-molecule inference:

```bash
python -m polyfold.predict --smiles "*CC(c1ccccc1)*"          # polystyrene
python -m polyfold.predict --smiles "*CC(c1ccccc1)*" --n 30   # degree of polymerisation 30
```

Output:

```
repeat unit: *CC(c1ccccc1)*   degree of polymerisation: not provided (normal for real data)
  Tg   =   376.5 K ( 103.3 C)   sigma_raw=12.8 -> sigma_cal=17.4
         68%: [359, 394]   95%: [342, 411]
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
  realdata.py          cleaning / deduplication / Murcko scaffold split (legacy or random)
  train_real.py        real-data training (pretrained init, physics prior, split/seed control)
  pretrain.py          masked-atom self-supervised pretraining
  foxflory.py          Fox-Flory prior (literature constants, not fabricated labels)
  copo.py              copolymer chain-level model (chain_mode: both/comp/type/none)
  baseline.py          classical baselines (Ridge / RF / XGBoost), reads the GNN number from a report
  eval_calibration.py  global vs value-binned vs similarity-binned conformal, all reported
  ood.py               similarity-error diagnostics and similarity-tier calibration
  predict.py           command-line inference
  train.py             synthetic-data training and the four validation experiments
  ablate.py            synthetic-data ablation (pipeline sanity check only)

scripts/
  reproduce.py         one-command reproduction with SHA-256 verification
  seq_variance.py      variance decomposition of the copolymer DFT table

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

- PolyMetriX, *npj Comput. Mater.* 2025
- PI1M, *Chem. Mater.* 2021
- Fox-Flory constants from *Polym. Chem.* 2026 educational review, Fig. 7

---

## Limitations (stated up front, not buried)

1. **No new method.** The architecture is a standard GNN; the contribution is experimental design.
2. **The numbers are not comparable to the literature.** 32.72 K is scaffold extrapolation; published
   25-31 K results are mostly random splits.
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

A full list of corrected claims and fixed defects is in [DESIGN.md section 14](DESIGN.md).

---

## License

Code under MIT. Data follows the licences of the original sources.
