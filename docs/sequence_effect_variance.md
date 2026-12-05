# Variance decomposition of the sequence effect

Date: 2026-12-05. Script: `scripts/seq_variance.py`. Output: `reports/seq_variance.json`.
Data: `data/raw/polybench_chemprop.csv`, 42,966 DFT-computed EA/IP values.

## Why this analysis exists

In `reports/copo_metrics.json`, removing the chain-level condition degrades EA MAE by +233% and IP MAE by
+350%, and the project documentation concluded that "the chain-level condition is the largest module".

But `no_chain` in `copo.py` removes **both** `fracA/fracB` (composition) and the `poly_type` one-hot
(sequence architecture), while the symmetric pair representation `[zA, zB, |zA-zB|, zA*zB]` gives
**identical** inputs for `fracA = 0.25` and `fracA = 0.75`. The degradation therefore measures
"composition and sequence disappear together" and cannot be attributed to sequence.

This analysis trains nothing. It decomposes variance directly on the DFT table to separate the two.

## Design of the data

| Factor | Levels | Note |
|---|---|---|
| monomer pair | 6,138 | full cross, no missing |
| composition `fracA` | 3 (0.25 / 0.5 / 0.75) | present for every pair |
| sequence type | block / random over all three compositions; alternating only at 1:1 | 6,138 x 7 = 42,966 |

Each `(pair, composition, type)` cell contains exactly one observation, and the labels are deterministic
DFT outputs, so **within-cell variance is pure sequence effect with no measurement noise**.

## Results

### 1. All three sequences present at 1:1 (18,414 rows)

| | eta-squared (pair) | eta-squared (type main effect) | eta-squared (pair x type) |
|---|---|---|---|
| EA | 98.2% | 0.67% | 1.1% |
| IP | 97.2% | 1.18% | 1.6% |

Type means for EA: alternating 2.759 < random 2.820 < block 2.889 eV, a full range of only 0.130 eV.

### 2. Spread across the three sequences at fixed composition

| | median | mean | p90 | p99 | max | share > 0.45 eV |
|---|---|---|---|---|---|---|
| EA | 0.109 | 0.155 | 0.358 | 0.635 | 1.276 | 4.95% |
| IP | 0.098 | 0.150 | 0.361 | 0.625 | 1.161 | 5.03% |

### 3. Composition effect (same pair, same type, 0.25 -> 0.75)

| | median | mean | p90 | max |
|---|---|---|---|---|
| EA | 0.347 | 0.361 | 0.648 | 1.339 |
| IP | 0.354 | 0.359 | 0.627 | 1.703 |

**The median composition spread is 3.2x the sequence spread** (0.347 vs 0.109 eV).

### 4. Full three-factor ANOVA (block + random, 6,138 x 3 x 2)

| Term | EA | IP |
|---|---|---|
| pair | 92.37% | 88.84% |
| pair x composition | **6.92%** | **9.38%** |
| composition (main effect) | 0.21% | 1.01% |
| pair x type | 0.28% | 0.39% |
| type (main effect) | 0.13% | 0.28% |
| composition x type | 0.01% | 0.02% |
| three-way | 0.08% | 0.08% |

Two things to note:

- Both main effects are tiny. Almost all of the effect sits in the `pair x factor` interactions, i.e.
  there is no global rule of the form "block is on average X higher than random"; the response is
  pair-specific.
- Within-cell type share: 1.82% (EA) / 2.82% (IP) at 1:1, but only 0.37% / 0.55% at 0.25 and 0.75.

### 5. Information ceiling (oracle MAE, conditional median)

| Information given | EA | IP |
|---|---|---|
| global mean | 0.519 | 0.422 |
| pair only | 0.1260 | 0.1242 |
| pair + sequence type | 0.1032 | 0.1027 |
| pair + composition | **0.0387** | **0.0376** |

- Composition removes 0.0873 / 0.0867 eV (-69%).
- Sequence type removes 0.0228 / 0.0216 eV (-18%).
- Ratio **3.8 : 1**; the two sum to 0.110 < 0.126, leaving 0.016 eV as a synergy term.

## Conclusions

**1. Of the +233% degradation, roughly four fifths comes from composition and one fifth from sequence
type.**

Scaling by 3.8 : 1, about 0.079 of the measured 0.100 eV degradation is composition and 0.021 is
sequence. The review's direction ("the bulk comes from composition") is right, but "the bulk" should be
stated precisely as 79%. Sequence is not zero.

**2. The section 10 heading should change from "chain-level condition is the largest module" to
"composition ratio is the first factor, sequence type the second (about one quarter)".**

The revised claim is both more accurate and harder to attack: it explains at once why `no_chain`
collapses (it loses composition) and why `with_chain` is not dramatically better (sequence alone is
worth about 18%).

**3. A new, checkable model diagnostic.**

| | measured test MAE | composition-only ceiling | difference |
|---|---|---|---|
| EA | 0.0429 | 0.0387 | model is 11% worse than a model blind to sequence |
| IP | 0.0303 | 0.0376 | model is 19% better than that ceiling |

Same architecture, same training: the EA channel did not cash in the sequence input, the IP channel did.
This is not "the chain-level condition is useless" but "the chain-level condition is only being used for
IP". It is also directly testable: check whether `with_chain` prediction error rises with the magnitude
of the pair x type interaction. If it does not, the model never learned the interaction.

**4. This is a census, not a sample.**

All 6,138 monomer pairs are included with no held-out set, so the eta-squared values need no confidence
interval. Their uncertainty comes only from whether DFT labels represent real polymers, which is
independent of sample size.

## Limitations

- Only the two electronic properties EA and IP are covered; this does not transfer to Tg, whose sequence
  effect would need a different dataset that this project does not have.
- Alternating exists only at 1:1, so at non-equimolar compositions "sequence type" is defined only by
  block versus random. Three labels do not span the full sequence degrees of freedom: block length and
  randomness are not parameterised.
- Each cell holds one observation, so "knowing everything" equals memorising; no saturated ceiling is
  reported. All three ceilings in the table are pooled, and a median estimated from 2-3 observations
  carries sampling error. Read them as orders of magnitude, not exact bounds.
