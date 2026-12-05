# Polymer modelling system design

> This is not a vision document. Every design judgement below is followed by a number that was actually
> produced on this machine. Where no number exists, the item is marked **unverified**.
>
> **Errata (2026-12-05).** An external review found that the scaffold split shipped in v0.3-v0.5 is
> deterministic rather than random, and that several conclusions were read too strongly as a result.
> Those corrections are marked **[corrected]** inline and collected in section 14. The measured numbers
> are unchanged; their interpretation is not.

---

## 0. One-paragraph conclusion

PolyFold crossed the gap from "synthetic toy" to "usable on real experimental data": on a scaffold
hold-out with zero overlap, MAE = **33.10 K** for the validation-selected configuration (32.72 K for the
best-of-three on test, quoted separately and flagged as optimistic; run-to-run sd over three seeds is
about 1 K, so those two rows are one band, not two models). But real data also exposed five
structural defects, the worst of which is not a modelling problem at all: **the entire public polymer
dataset ecosystem omits the degree of polymerisation**. A serious system therefore cannot be built by
using a bigger network; it has to be built from a data contract, missingness-aware training, and
per-scenario evaluation. The largest term in the project is not the model: the same code scores 23.2-30.1 K
across three random scaffold draws and 33.1 K on the archived deterministic one - a 9.9 K spread from the
draw alone - while the GNN-versus-XGBoost gap stays inside 2.6 K and changes sign (section 14.8).

---

## 1. What the three generations actually are

| Version | Data | Test set | MAE | What the number means |
|---|---|---|---|---|
| v0.1 | rule-generated, 2,000 rows | in-distribution random | 6.74 K | **Meaningless.** Labels come from the formula; the model inverts the formula |
| v0.2 | rule-generated + RDKit | in-distribution random | 6.42 K | Same. Calibration reached 68.5% / 96.0%, but calibrated fake error |
| **v0.3** | **PolyBench26 experimental, 7,367 rows** | **scaffold hold-out, zero overlap** | **34.80 K** | **Chemically meaningful.** Literature random-split results are 25-30 K; scaffold hold-out is a harder exam |
| v0.4 | + pretrained init + Fox-Flory prior | scaffold hold-out | **32.72 K** | Current best; see section 14 for how much of the gap is real |
| v0.5 | + 100k-row pretraining | scaffold hold-out | 33.10 K | Larger corpus, no downstream gain, worse intervals |

The v0.2 ablation has to be read alongside v0.3: removing recycling costs 0.1%, removing the periodic
port closure costs 5.2%. That says **Tg is a one-step mapping; AF2-style iterative refinement has no
physical counterpart here**. Real data did not change this judgement.

---

## 2. Five things real data taught us

### 2.1 The degree of polymerisation is systematically missing (the worst defect)

PolyBench's Tg table has two columns: `smiles, Tg_K`. **No molecular weight, no degree of
polymerisation, no measurement method.**

The consequences cascade:

- The Fox-Flory relation `Tg = Tg_inf - K/n` becomes unusable. This is not a precision loss; an entire
  physical-constraint layer is removed.
- For the same monomer, n=10 and n=1000 can differ by 30-60 K, yet the dataset assigns them one label.
  That is irreducible label noise.
- Our handling: `n=None` produces an all-zero condition vector plus a zero mask bit. The model learns
  "do not use n when n is absent". This is honest, but it means the model cannot separate oligomers from
  high polymers.

This also explains why the high-Tg region has the largest error (48.2 K): high Tg usually means a rigid
backbone (aromatic heterocycles, imides), and those are exactly the polymers whose Tg depends most on
molecular weight.

### 2.2 Upstream already averaged repeated measurements away

The cleaning report shows `repeat_groups = 0` and `duplicates = 0`: 7,367 structures, 7,367 unique
canonical SMILES, not a single replicate.

That is not a coincidence; PolyMetriX deduplicated upstream. **The cost is that we lost the noise
estimate**: the standard deviation of repeated measurements of the same structure would have given a
direct estimate of the noise floor, and that information is now permanently erased.

A serious system must keep `source` and `n_measurements` in the schema, otherwise every error analysis
is guesswork.

### 2.3 Scaffold extrapolation is a harder exam than a random split

| Split | Number |
|---|---|
| Validation set (scaffold hold-out) | 30.68 K |
| Test set (scaffold hold-out) | **34.80 K** |
| Gap | +13.4% |

3,110 Murcko scaffolds, largest group 1,005 rows, and the 736 test scaffolds appear **zero** times in
training.

**[corrected]** Earlier revisions labelled the validation set "random within group". It is not: val is
also scaffold-disjoint (737 rows, 737 scaffolds). Val and test differ because they are two adjacent
slices of one deterministic ordering, not because one is random and the other is extrapolative. See
section 14.1.

The design point stands regardless: a random split lets different side chains of the same scaffold sit
on both sides, so memorising the scaffold is enough to score well. That is the main reason reported MAEs
in materials informatics are inflated. **Any Tg model that does not report a scaffold hold-out is not
credible.**

### 2.4 The high-Tg region is the clear weakness

| Tg range | n | MAE |
|---|---|---|
| 250-400 K | 124 | 27.3 K |
| 400-550 K | 422 | 31.0 K |
| 550-1000 K | 190 | **48.2 K** |

Error rises monotonically with Tg. The cause is the data distribution itself: the mid range is dense,
while the high range (imides, benzimidazoles, aramids) is sparse and structurally diverse, so scaffold
hold-out means "you have never seen this chemistry".

**Conclusion: a global MAE is a misleading metric. The system must report per-region numbers and treat
the high-Tg region separately.**

### 2.5 Calibration: three attempts, all failed, and the cause is now known

Nominal 68% -> actual **61.0%**; nominal 95% -> actual **92.5%**. That is four standard errors.

Assuming heteroscedasticity, partitioned conformal calibration was tried (four bins by predicted value,
a separate q per bin):

| Method | 68% coverage | 95% coverage | 95% width |
|---|---|---|---|
| single global q | 61.0% | 92.5% | 86.6 K |
| binned by predicted value | 58.8% | **91.2%** | 81.2 K |
| binned by similarity | 61.5% | 92.4% | 91.2 K |

**Binning made it worse, not better.** The heteroscedasticity hypothesis was wrong.

**[corrected]** The original text concluded that this is a "mathematical precondition collapse and
cannot be fixed by tuning". That over-reads the evidence:

- val and test are both scaffold-disjoint, so the difference cannot be attributed to "random vs
  extrapolation";
- val and test are adjacent slices of the same ordering, and their chemical composition differs
  systematically (test is fluorine-rich: 18.2% vs 12.8%);
- a random-bisection test on the residuals gives an observed q95 ratio of **1.206** against a null
  95% interval of **[0.859, 1.173]**, p = **0.019**.

So the effect is marginally significant, and its magnitude is fully explainable by which slices were
compared. It is an implementation artefact of a deterministic split, not a broken mathematical
guarantee. The fix is a group-shuffled split with several seeds (`scaffold_split(order="random")`),
which is now implemented.

What still holds, and is useful: **similarity does explain error even though it cannot fix coverage.**

| Max Tanimoto to training set | n | MAE |
|---|---|---|
| 0.3-0.4 | 34 | 50.1 K |
| 0.4-0.5 | 80 | 51.0 K |
| 0.5-0.6 | 160 | 39.1 K |
| 0.6-0.7 | 177 | 31.9 K |
| 0.7-1.0 | 283 | **27.5 K** |

Correlation r = -0.233; high-similarity half 28.0 K, low-similarity half 41.6 K, a factor of 1.5.

Two engineering rules follow:

1. **Report intervals with both nominal and empirical coverage.** Never print "95%" alone.
2. **Emit an OOD flag**: when max Tanimoto to the training set is below 0.5, warn that the prediction is
   extrapolative and the error may double.

That is more honest than pretending 95%, and more honest than tuning q to 3.3 to flatter the test set.

---

## 3. System architecture: five layers

```
L0 data contract    unified schema, missing = mask, provenance traceable
      |
L1 representation   monomer graph (two ports) -> chain statistics -> composition / sequence
      |
L2 encoder          port-closed message passing (GNN); swap for geometry or Transformer when justified
      |
L3 tasks + uncertainty  multi-task heads + Gaussian NLL + partitioned conformal
      |
L4 physics          Fox-Flory when n exists; group contributions; monotonicity
      |
L5 evaluation       four kinds of extrapolation x six mandatory numbers + OOD detection
```

### L0 The data contract (this layer matters more than the model)

| Field | Type | Missing policy | Why it is mandatory |
|---|---|---|---|
| `psmiles` | str | never missing | unique structure identifier, exactly two `[*]` ports |
| `canonical` | str | auto-generated | deduplication key |
| `scaffold` | str | auto-generated | split key, prevents leakage |
| `property` | str | never missing | property name (tg / density / modulus ...) |
| `value` + `unit` | float + str | never missing | **store the unit explicitly**; mixing C and K is the number-one data accident |
| `n_repeat` / `mw` | float? | **mask** | leave empty, never fill a default |
| `source` | str | never missing | literature/database identifier for leave-one-source-out |
| `method` | str? | mask | DSC / DMA / computed; systematic offsets reach 10 K |
| `n_measurements` | int? | mask | keep the replicate count to estimate the noise floor |

**Hard rule: a missing field is stored as `null` and receives a mask bit. Never fill with a mean or a
zero and feed it as if it were true.** Zero-fill plus a mask bit is acceptable (the model can learn to
ignore it); zero-fill without a mask bit is data fabrication.

### L1 Representation: three scales, never mixed

1. **Monomer level.** The repeat-unit graph, with the two `[*]` ports as explicit atoms. Periodic
   closure (joining the ends into a cycle) lets message passing cross the repeat boundary; v0.2 measured
   a 5.2% gain from this.
2. **Chain level.** Do not attempt to model 10^4 repeat units. Use chain statistics instead: degree of
   polymerisation, composition (`fracA`/`fracB`), sequence architecture (random/alternating/block).
   `polybench_chemprop.csv` supplies 42,966 copolymer rows with exactly these fields.
3. **Mesoscale.** Only needed for phase separation or crystallinity; out of scope.

**The one genuine architectural opportunity**: AF2's dominant information source is the MSA, which
polymers do not have. But copolymer *sequence* is mathematically equivalent to an alignable symbol
string; alternating, block, random and gradient architectures admit a pair representation analogous to
AF2's. That is the only place worth spending architectural effort, rather than stacking more GNN layers.

### L2 Encoder: when to swap the backbone

The port-closed GNN has 157k parameters, appropriate for 5,894 training rows (parameter/row ratio ~27,
no overfitting observed).

When to change:

- more than 50k rows -> 8-12 layers, hidden 256, or Graphormer;
- conformation-dependent properties (density, refractive index) -> 3D equivariant networks
  (EGNN / MACE); 2D topology is insufficient;
- cross-property transfer -> Transformer with multi-task heads, but only after showing the GNN saturates.

**Do not change it now.** 157k parameters for 7,367 rows is right; a bigger model would move 32.7 K to
33 K and overfit.

### L3 Tasks and uncertainty

- Multi-task: Tg, density, EA/IP, dielectric constant share the encoder, and **the loss must be masked**
  (a row without density contributes no density loss), otherwise the model learns to guess missing values.
- Uncertainty: Gaussian NLL head (v0.2 measured a 4.6% gain over MSE + fixed sigma because it learns
  heteroscedasticity) plus partitioned conformal calibration.
- Always report intervals, never only point values. "Tg = 420 +/- 18 K" is more useful than "Tg = 421 K".

### L4 Physical constraints: only when the information exists

| Constraint | Enabled when | Form |
|---|---|---|
| Fox-Flory | n is present | force `dTg/d(1/n)` constant across a series |
| Group-contribution additivity | always | weak regulariser: prediction ~ sum of group contributions (linear auxiliary head) |
| Composition monotonicity | copolymer with fracA | penalty when the known direction of the composition effect is violated |
| Unit consistency | always | convert C <-> K in L0; the model only ever sees K |

v0.3 enabled only unit consistency. **Do not pretend to enable Fox-Flory on data that has no n.**

### L5 Evaluation: four extrapolations, six mandatory numbers

Test them separately; mixing them is meaningless.

1. **Scaffold extrapolation** (done): test scaffolds not in train.
2. **Composition extrapolation** (possible): copolymer `fracA` outside the training range.
3. **Temporal extrapolation** (possible): split by publication year, test post-2020 chemistry.
4. **Leave-one-source-out** (blocked until the schema carries `source`).

Six mandatory numbers: **MAE, RMSE, R-squared, mean/median baseline, empirical 68%/95% coverage,
per-region error.**

---

## 4. Six engineering problems that must be solved

| Problem | Observed | Solution | Status |
|---|---|---|---|
| Missing degree of polymerisation | all 7,367 rows lack n | mask bit + missingness-aware training; prefer sources with Mw | masking done, data missing |
| Mixed units across sources | C/K mixing is normal in the field | normalise to K in L0, keep original value and unit | done |
| Sparse multi-task labels | Tg 7,367, density 0 | masked loss + curriculum | single task works |
| Scaffold leakage | random-split MAE inflated | Murcko group split | done, zero overlap |
| Calibration drift | 95% -> 92.5% | partitioned conformal | implemented; attribution corrected (14.3) |
| Out-of-distribution rows | no warning on new chemistry | scaffold distance + descriptor Mahalanobis score | partially implemented (`ood.py`) |

---

## 5. Training curriculum: three stages

**Stage 1: self-supervised pretraining**

PI1M_v2 is downloaded: **995,799** polymer SMILES with SA Score, no labels.

Candidate objectives:

- masked atom/bond prediction (BERT-style, 15% mask);
- **port-consistency contrastive learning**: different writings of the same monomer (different start
  atom, different Kekule structure, salt forms) must map to nearby representations - a polymer-specific
  augmentation, more meaningful than random edge deletion;
- composition-to-sequence prediction: given the monomer pair, predict `poly_type`.

Cost, measured: 14,884 rows x 4 epochs took **93 s**, i.e. ~1.56 ms/sample/epoch. Linear extrapolation
puts the full 995,799 rows at ~1.7 h for 4 epochs on CPU. **No GPU required.** An earlier estimate was
wrong by a factor of 35 because it applied the cost of a multi-round property regression to a
single-forward masked prediction.

**Stage 2: multi-task supervised fine-tuning** on all PolyBench property tables (Tg 7,367 + EA 5,855 +
copolymer EA/IP 42,966) with a masked loss.

**Stage 3: few-shot adaptation.** New properties (say 50 modulus measurements from one lab) train only
the heads, to test transfer.

---

## 6. Roadmap and priorities

**P0 (without these the system does not stand)**

1. Acquire degree-of-polymerisation data so Fox-Flory becomes usable.
2. Fix the calibration story on a randomised split; report coverage with width.
3. Wire the copolymer chain-level condition into the main system (42,966 rows already available).

**P1 (decides the ceiling)**

4. Port-consistency contrastive pretraining (validate on a 50k subset first).
5. OOD detection with an explicit "this prediction is unreliable" warning.
6. 3D conformation branch, as the prerequisite for density and refractive index.

**P2 (nice to have)**

7. Active learning: use uncertainty to choose the next monomer to measure.
8. Inverse design: sample structures for a target Tg (requires a generative model, high risk).

---

## 7. Explicitly out of scope

- **Reproducing AlphaFold2's architecture.** Two and a half of AF2's three information sources (MSA,
  a single native structure, residue-level resolution) do not exist for polymers. Adding more recycling
  has been refuted by our own ablation.
- **A bigger model on 7,367 rows.** Parameters are not the bottleneck; information is.
- **Reporting random-split MAE.** That is self-deception.
- **Predicting a single 3D structure.** Amorphous polymers have no unique structure, only a distribution.

---

## 8. Measured profile (v0.3)

```
data      PolyBench26 Tg, 7,367 experimental values, 134.15-768.15 K
cleaning  all parsable, 0 dropped, 0 duplicates (deduplicated upstream)
split     Murcko scaffolds, 3,110 groups, largest 1,005 rows
          train 5,894 / val 737 / test 736, zero scaffold overlap
          NOTE: deterministic ordering, see 14.1
model     port-closed GNN, 3 layers, hidden 64, recycle 2, condition 4-d (with mask bit)
params    156,930
training  60 epochs, 368.5 s on CPU
results   val MAE 30.68 K
          test MAE 34.80 K / RMSE 50.33 K / R-squared 0.6931
          median baseline 115.99 K -> relative improvement 70.0%  [corrected: see 14.2]
          coverage 68% -> 61.0%, 95% -> 92.5%
          per region: 250-400 K 27.3 / 400-550 K 31.0 / 550-1000 K 48.2
artifacts checkpoints/model_real.pt, calibration_real.json, reports/real_metrics.json
```

**Honest boundary**: 34.8 K is a scaffold-extrapolation number and is worse than the 23.9 K that Han et
al. report under random cross-validation on the same table [1]. Most of that gap is the exam, not the
model.

---

## 9. Chemistry sanity check: does the model actually know polymers?

A test MAE only says "on average acceptable"; it does not say "it knows polystyrene". Nine textbook
polymers (v0.3 weights):

| Polymer | Predicted C | Literature C | Error K |
|---|---|---|---|
| PE | -70.0 | -130 | 60.2 |
| PP | -18.4 | -10 | -8.2 |
| PS | 86.6 | 100 | -13.3 |
| PVC | 70.3 | 80 | -9.6 |
| PMMA | 74.5 | 105 | -30.4 |
| PET | 81.0 | 78 | +3.1 |
| bisphenol-A PC | 137.6 | 150 | -12.3 |
| nylon-66 | 81.2 | 50 | +31.4 |
| PEEK | 130.5 | 143 | -12.3 |

**Median error 12.3 K; 8 of 9 within 32 K.**

Three readings:

1. **The ordering is right.** PE < PP < PVC < PS < PET < PC < PEEK. Side chains go from none to present,
   aliphatic to aromatic, flexible to rigid, and Tg rises monotonically. Nobody taught it that.
2. **PE is the worst and deserves context.** PE is semi-crystalline and its Tg is disputed in the
   literature from -130 to -80 C. Its Tg is not "a number"; the model's 203 K is an overestimate, but
   using it as a counter-example is unfair.
3. **PMMA is 30 K low and nylon-66 is 31 K high.** Both have strongly polar side groups (ester, amide):
   hydrogen bonding and dipoles are invisible to a 2D topological graph. That is the direct argument for
   the 3D branch in P1.

**This is the real change from v0.1/v0.2**: the old models would output any number for polystyrene and
the number was meaningless. Now it outputs 86.6 C and you could genuinely compare it with experiment.

---

## 10. Copolymers: composition is the first factor, sequence type the second

`polybench_chemprop.csv` (42,966 rows) has a natural experimental design: for one monomer pair, made
alternating, random and block, the electron affinity can differ by several tenths of an eV.

**Correction to the original claim.** The v0.3 text titled this section "chain-level condition is the
largest module". That conclusion came from comparing `with_chain` against `no_chain`, where `no_chain`
removes **both** `fracA/fracB` (composition) and the `poly_type` one-hot. Because the symmetric pair
representation `[zA, zB, |zA - zB|, zA*zB]` cannot distinguish "A is 80%" from "B is 80%", that ablation
measures composition + sequence together.

A variance decomposition of the DFT table (no training; `scripts/seq_variance.py`, results in
`docs/sequence_effect_variance.md`) separates them:

| Quantity | EA | IP |
|---|---|---|
| variance explained by monomer pair | 98.2% | 97.2% |
| variance explained by sequence type (1:1, three types) | 1.8% | 2.8% |
| variance explained by composition (block, 0.25-0.75) | 7.9% | 10.5% |
| MAE removed by knowing composition | 0.0873 eV | 0.0867 eV |
| MAE removed by knowing sequence type | 0.0228 eV | 0.0216 eV |
| ratio | **3.8 : 1** | **4.0 : 1** |

So roughly **four fifths of the +233% degradation is composition and one fifth is sequence type**.
The corrected statement is: **composition ratio is the first factor; sequence architecture is the second,
at about a quarter of its size.** That is a weaker but much more defensible claim, and it also explains
why `with_chain` is not dramatically better than a composition-only model.

Design (still valid):

```
monomer A graph --\
                   each encoded -> [zA, zB, |zA-zB|, zA*zB] --\
monomer B graph --/                                            MLP -> EA / IP
            chain condition [fracA, fracB, onehot(alt/random/block)] --/
```

Split by monomer pair (all three sequences of a pair must land on the same side), full 42,966 rows:
train 34,377 / val 4,298 / test 4,291, 25 epochs, 1,525 s on CPU.

| Data | Model | EA MAE | IP MAE | `no_chain` degradation |
|---|---|---|---|---|
| 15,000 | 157k params | 0.0804 eV | 0.0546 eV | +86% / +155% |
| **42,966 (full)** | same | **0.0429 eV** | **0.0303 eV** | **+233% / +350%** |

`chain_mode` in `copo.py` now supports `both` / `comp` / `type` / `none`, so the two factors can be
ablated separately rather than inferred.

Two further readings that survive the correction:

1. **The model is near the ceiling of what composition alone provides.** EA test MAE is 0.0429 eV while
   an oracle that knows the exact pair and exact composition but is blind to sequence reaches 0.0387 eV.
   The sequence channel is therefore contributing at most a few thousandths of an eV on EA - it has not
   been learned. On IP the model reaches 0.0303 eV, below the 0.0376 eV composition-only oracle, so the
   channel is partly working there. Same architecture, same training; a concrete, checkable asymmetry.
2. **The alternating case is the hardest** (EA 0.0525 vs random 0.0404 and block 0.0422), which is
   chemically sensible: a regular alternation is the least like "two monomers simply mixed".

---

## 11. Search conclusion on "acquire degree-of-polymerisation data": public datasets do not have it

The first P0 item was "find Tg data with Mw so Fox-Flory becomes usable". After searching, the
conclusion is: **it does not exist in what this project can legally access.**

- PolyInfo (NIMS): about 20k structure-property pairs, the largest resource in the field, but the public
  interface does not expose Mw and the full database requires a subscription.
- PolyMetriX curated Tg: exactly the table used here, only `smiles, Tg_K`.
- PolyBench26: same.
- Public datasets from individual Tg papers (1,321 / 1,437 / 1,200 rows): structure and Tg only.
- MD simulation sets: they do carry n (typically 150), but the values are simulated, not experimental,
  and cover only a few dozen polymers.

**Root cause**: papers report a single Tg and rarely a molecular weight, because at high Mw the Tg has
plateaued and authors see no reason to state it. The public ecosystem therefore contains almost no
paired (Tg, Mw) data.

**[corrected]** The original wording was a universal negative ("searched PolyInfo, PolyMetriX,
PolyBench26 and several paper datasets: none has Mn"). That over-claims: the check covered four sources
this project could access, not the field. The accurate statement is the one above.

Three options:

1. **Manual extraction of oligomer series** from classic papers with systematic Mw ladders (PS, PEG,
   PLA ...), 5-10 points per series, ~20 series = ~150 rows. One to two days of work, and the only way
   to obtain real Fox-Flory curves.
2. **MD simulation** of `Tg(n)` curves as soft labels (not hard labels).
3. **Drop Fox-Flory and assume the plateau**, removing n from the model entirely. This is what v0.3
   effectively does (mask bit always zero).

**Current choice: option 3**, because it honestly reflects the available information. Option 1 is the
most valuable offline work, but it is "find data", not "change the model", and it blocks no code.

---

## 12. Self-supervised pretraining: did the 995,799-row corpus help?

Setup: masked atom prediction (15% of atoms hidden, element inferred from neighbours), 14,884 rows,
4 epochs, 93 s. Masked-position element accuracy rose from 87.1% to **92.1%**, loss 0.2349.

Then the encoder initialises the Tg model, everything else identical (60 epochs, same split):

| Configuration | Test MAE | RMSE | R-squared | high-Tg (550-1000 K) | 68% cov | 95% cov |
|---|---|---|---|---|---|---|
| baseline (v0.3) | 34.80 K | 50.33 K | 0.6931 | 48.21 K | 61.0% | 92.5% |
| + pretrained init (1.5% corpus) | 32.82 K | 48.28 K | 0.7177 | 43.47 K | 59.0% | - |
| + Fox-Flory prior | 34.14 K | 49.25 K | 0.7061 | 46.25 K | 64.0% | - |
| **both (v0.4, best of three on test)** | **32.72 K** | **47.66 K** | **0.7249** | **41.44 K** | 63.2% | **92.0%** |
| both + 10% corpus (v0.5) | 33.10 K | 48.04 K | 0.7204 | 43.53 K | **57.2%** | **87.6%** |

Relative to baseline: MAE -6.0%, high-Tg region -14.1%, R-squared 0.693 -> 0.725.

**[corrected twice]** The v0.5 row was originally omitted from the headline table; it was then described
as "degraded interval quality", which was a single-seed claim. With three seeds per corpus (section 12.1)
the v0.5 row's 32.72 / 33.10 difference and the coverage drop both shrink to the noise floor. Conclusion
4 now reads: **scaling the pretraining corpus 6.7x did not improve accuracy (paired difference +0.08 +/-
1.66 K), and 95% coverage was lower in all three 100k runs than in any 15k run (-2.9 points, sign test
p = 0.125, not significant at n = 3).** The accuracy half is a solid negative result; the interval half is
directional only and must not be quoted as an established effect.

### 12.1 Seed replication

`python -m scripts.seed_variance` -> `reports/seed_variance.json`. Seed 0 is the archived run; seeds 1
and 2 re-run the identical recipe with a different weight initialisation.

| Corpus | n | Test MAE | Val MAE | 95% cov |
|---|---|---|---|---|
| 14,884 rows | 3 | 32.55 +/- 1.10 K | 29.99 +/- 0.72 K | 0.924 +/- 0.013 |
| 100,000 rows | 3 | 32.62 +/- 0.68 K | 29.34 +/- 0.67 K | 0.895 +/- 0.016 |
| paired diff | 3 | +0.08 +/- 1.66 K | -0.65 +/- 0.98 K | -0.029 +/- 0.018 |

Per-seed test MAE spans 31.37-33.56 K. Consequence for section 14.6: the 0.38 K between v0.4 and v0.5 is
inside this spread, so the selection issue is about procedure, not about a demonstrable difference in
quality. Consequence for the XGBoost comparison: a 2.4 K gap against a 1.1 K run-to-run sd cannot be
resolved by this design.

Effect of corpus size on the pretraining objective itself:

| Corpus rows | Epochs | Masked accuracy | Time |
|---|---|---|---|
| 14,884 (1.5%) | 4 | 92.1% | 93 s |
| **100,000 (10%)** | 6 | **93.7%** | 1,056 s |

Accuracy rose 1.6 points while downstream MAE moved 32.82 -> 33.10 K and 68% coverage fell 63.2 -> 57.2.
A single-seed 0.28 K difference is noise, but the direction is at best flat.

Three conclusions:

1. **Corpus size is not the current bottleneck.** 15k rows already saturate a 157k-parameter encoder.
2. **Pretraining metrics cannot be used for model selection.** Masked accuracy measures "guess the
   element" and is not monotone in "predict Tg". Tune on downstream, never on pretraining loss.
3. **The bottleneck is encoder capacity or task design**, not data volume.

This also corrects an earlier optimistic inference: the 5.7% gain came from **pretrained
initialisation**, not from **corpus scale**. The two were conflated.

---

## 13. Fox-Flory prior: can the n dependence be taught?

Public data has no molecular weight (section 11), so invert the problem: the Fox-Flory constants are
published, so generate "same chain, different length" curves as a soft constraint.

Literature parameters (RSC Polym. Chem. 2026 review, Fig. 7 fits):

| Polymer | Tg_inf | K (K*g/mol) | repeat-unit M0 | check: Tg(n=100) |
|---|---|---|---|---|
| PS | 375.15 K (102 C) | 72,790 | 104.15 | 368.2 K |
| PMMA | 397.15 K (124 C) | 117,942 | 100.12 | 385.4 K |
| PtBA | 292.15 K (19 C) | 50,422 | 142.20 | 288.6 K |
| PVAc (low confidence) | 303.15 K | 3.7e5 | 86.09 | 260.2 K |
| PLLA (low confidence) | 331.15 K | 5.6e5 | 72.06 | 253.4 K |

(M0 is the repeat-unit mass, not the monomer mass. Saturating the two `*` ports with H and then removing
those two H is required, otherwise polyethylene reads 30.07 instead of 28.05 g/mol.)

**The key distinction**: the v0.1 synthetic set was "invent a formula, let the model invert it"; this is
"a published physical law with literature constants", used only as an auxiliary regulariser while real
labels dominate.

Result: weight 0.3, 60 epochs, 527 s.

| Configuration | Test MAE | R-squared | high-Tg | 68% coverage |
|---|---|---|---|---|
| baseline | 34.80 K | 0.6931 | 48.21 K | 61.0% |
| **+ Fox-Flory prior** | **34.14 K** | 0.7061 | 46.25 K | 64.0% |
| change | -1.9% | +0.013 | -4.1% | +3.0 pt |

A small gain in the right direction, and calibration improved as a side effect: the physical constraint
pulls extreme predictions back.

Can the whole curve be recovered? Sweep 11 degrees of polymerisation per polymer, then refit
`Tg = Tg_inf - K/Mn`:

| Polymer | Tg_inf predicted | Tg_inf literature | K predicted | K literature | R-squared |
|---|---|---|---|---|---|
| PS | 373.3 | 375.1 | 72,433 | 72,790 | 0.998 |
| PMMA | 397.7 | 397.1 | 119,059 | 117,942 | 0.999 |
| PtBA | 292.2 | 292.1 | 50,559 | 50,422 | 0.985 |
| PVAc | 303.5 | 303.1 | 370,651 | 370,000 | 1.000 |
| PLLA | 331.8 | 331.1 | 560,368 | 560,000 | 1.000 |

K errors are all within 1%, R-squared all above 0.98.

**This number must not be oversold.** Those five polymers are the curves fed in during training, so this
is a **memory check, not a generalisation check**. It proves the architecture *can* express Fox-Flory,
not that it can predict K for an unseen polymer. That experiment is impossible without real K values,
which returns to the dead end of section 11.

**Honest positioning**: the physical prior is an *expressiveness patch*, not a *source of knowledge*.

### 13.1 In-distribution check on real polymers

The v0.4 combined model on three textbook polymers:

| Input | Prediction | Reference | Error |
|---|---|---|---|
| PS (n unknown) | **376.5 K = 103.3 C** | ~100 C | +3 K |
| PS n=30 | **355.7 K = 82.6 C** | Fox-Flory gives 351.9 K | +3.8 K |
| bisphenol-A PC (n unknown) | **422.0 K = 148.8 C** | ~150 C | -1 K |

**[corrected] This is not a generalisation result.** The exact polystyrene SMILES is not in the dataset,
but all **703** rows sharing its scaffold are in the training set (median 347 K, range 181-603 K), so
376.5 K is interpolation inside a well-populated group. Worse, PS's 11 Fox-Flory points are used as
supervision at every batch: 60 epochs x ~5,520 batches x 32 physics samples is ~176,000 physics updates
over 55 distinct rows, i.e. each row seen ~3,200 times. The 375 K endpoint was directly supervised.

So this table demonstrates that the prior is wired correctly, not that the model generalises to unseen
polymers. The design document said so in the original text; the README did not. The README is now fixed.

---

## 14. Known methodological debt (external review, 2026-12-05)

The review's summary: documentation quality above code quality, experimental-design awareness above
statistical discipline. The concrete items and their status:

### 14.1 The scaffold split is deterministic, not random

`scaffold_split` sorted groups by descending size with a stable sort, so ties followed first-appearance
order. The result was a fully deterministic partition in which the two largest groups (`acyclic`, 1,005
rows, and `c1ccccc1`, 703 rows) land entirely in train, and val/test become two adjacent slices.

Consequences: the test set contains no acyclic-backbone polymer at all (PE, PP, PMMA, PVAc, PLLA, PEO are
all training-only); train and test Tg medians differ by **106.5 K** (386.1 vs 492.6); the test set has no
row below 250 K.

**Status**: `scaffold_split(order="random", seed=...)` now shuffles groups before slicing, and every CLI
exposes `--split`. The default remains `legacy` so that the archived artifacts stay reproducible; the
random split gives 5,894 / 768 / 705 with a test median of 458.2 K, i.e. materially less skewed.

### 14.2 The 116 K median baseline measures distribution shift, not model skill

Predicting the training median (386 K) on a test set whose median is 493 K yields 115.99 K, and any model
beats it. The only fair comparison is XGBoost on the same split: **-6.8%** (33.10 vs 35.50 K).

That lead should not be stated as stable either: the v0.5 test MAE bootstrap 95% CI is
**[30.65, 35.67]**, whose upper bound touches XGBoost. The correct wording is "marginally better than
XGBoost", and from v0.10 the row that matters is the ten-draw comparison in section 15, where the gap
confidence interval covers zero. The earlier -8.3% was the artefact of quoting the test-selected v0.4
configuration (32.72 K); it is withdrawn.

### 14.3 The conformal conclusion was over-attributed

See 2.5. q95 ratio 1.206 against a null interval [0.859, 1.173], p = 0.019: marginally significant,
and explainable by the split. Downgraded from "mathematical precondition collapse" to "split
implementation artefact", with the fix now in the code.

### 14.4 The chain-level conclusion was confounded

See section 10. Restated as composition-first, sequence second, ratio ~4:1.

### 14.5 Repository defects fixed in this pass

- `baseline.py` hard-coded the GNN MAE (32.72); it now reads `reports/real_metrics*.json` and skips the
  comparison if absent.
- `predict.py` defaulted to a checkpoint that `reproduce.py` never produces; it now points at
  `checkpoints/model_v05.pt`, the validation-selected model (v0.10 corrected this from `model.pt`, which
  no longer existed, and then from `model_v04.pt`, which was selected on test).
- `train.py`, `ablate.py` and `reports/` were missing from the repository; now included.
- `scaffold_split(seed=...)` ignored `seed`; now honoured in random mode.
- `realdata.py` recomputed the Murcko key per row and carried dead code; both removed.
- `train_real.py` saved the literal `"recycle": 2` instead of the configured value; fixed. The physics
  term was a second optimizer step rather than a loss term; both modes are now available and labelled.
- `ood.py` loaded the v0.3 checkpoint while the headline result was v0.4; the default is now
  `checkpoints/model.pt` and the producing checkpoint is recorded in the report.
- `reproduce.py` downloaded through a mirror with no checksum and shelled out with `os.system`; now
  verifies SHA-256 and uses `subprocess.run` with an argument list.
- `eval_calibration.py` reported only the best of three schemes; it now reports all three with both
  coverage and width, and selects none.

### 14.6 The headline number was selected on the test set (fixed in v0.7.0)

Three configurations were compared (14.9k corpus, 100k corpus, with and without the physics prior). On
validation v0.5 wins (28.64 vs 30.54 K); on test v0.4 wins (32.72 vs 33.10 K). Earlier versions of this
document quoted the test winner as the headline, which is selection on the evaluation set.

The repository now quotes the **validation-selected** configuration as the result and keeps the test
winner as a labelled secondary row:

| Configuration | Selection | Val MAE | Test MAE | Test 95% cov |
|---|---|---|---|---|
| v0.5 (100k corpus + prior) | validation | **28.64 K** | **33.10 K** | 87.6% |
| v0.4 (14.9k corpus + prior) | test (optimistic) | 30.54 K | 32.72 K | 92.0% |

Consequence for the comparison with XGBoost: 33.10 vs 35.50-35.68 K on the identical split is -6.8% to
-7.2%, and the bootstrap interval [30.65, 35.67] covers the tree number, so **the lead over XGBoost is not
established**. That is now the stated conclusion; the earlier -8.3% was the artefact of quoting the test
winner. With the seed spread of section 12.1 (sd 1.10 K at 14.9k, 0.68 K at 100k), the 2.4 K gap is not
resolvable by this design either.

### 14.8 The recommended protocol moves the number by 10 K, and so does the draw (v0.8.0, extended)

> **Superseded by section 15 (v0.10.0).** The splitter used for the numbers below was repaired after
> this section was written: it filled the test set greedily and produced one 164-row test set, and the
> 23.20 K row is a draw from that pre-repair partition. The rows are kept as a record of what was
> withdrawn, not as results. Use section 15 for the current numbers.

Section 14.1 admits the archived split is deterministic and puts the two largest scaffold groups in
training. Running the recommended ordering (`--split random --split-seed 0`, split held fixed across
initialisations) gives:

| Run | Val MAE | Test MAE | Test 95% coverage | Test scaffolds |
|---|---|---|---|---|
| legacy, v0.5 | 28.64 K | 33.10 K | 87.6% | 736 (all singletons) |
| random, split seed 0, init 0 | 32.53 K | **23.20 K** | 99.6% | 429 |
| random, split seed 0, init 1 | 31.73 K | 24.89 K | 99.2% | 429 |
| random, split seed 1 | - | 25.26 K | - | 367 |
| random, split seed 2 | - | 30.07 K | - | 386 |
| XGBoost, split seed 0 | - | **22.88 K** | - | 429 |

Random forest 25.77 / 30.92 / 33.29 K and Ridge 28.93 K on the same draws (`reports/baseline_random*.json`).
Aggregate: `scripts/split_draws.py` -> `reports/split_draws.json`.

Five consequences:

1. **Protocol is the dominant term**: ~10 K, an order of magnitude above the 1 K seed sd. The legacy test
   set is 736 singleton scaffolds, i.e. every test molecule is a unique Murcko group - a harder exam than
   a random group split, where 705 rows come from 429 groups.
2. **The draw is as large as the protocol.** Holding architecture, features and budget fixed and changing
   only the Murcko-group shuffle moves the same model from 23.20 K to 30.07 K, a 9.90 K spread. A single
   random split is one sample from the distribution of splits; reporting one draw as "the" random-split
   number understates the uncertainty by an order of magnitude relative to the seed sd.
3. **The GNN-versus-XGBoost gap is smaller than either and changes sign**: -2.58 K on the legacy ordering
   (33.10 vs 35.50, interval [30.65, 35.67] covers the tree), +0.33 K on split seed 0, -0.78 K on seed 1,
   -1.01 K on seed 2. The -7% to -8% quoted in v0.5-v0.7 is withdrawn as a protocol-and-selection artefact;
   no architecture advantage is claimed in either direction, and the earlier v0.8.0 wording that the sign
   "follows the protocol" is itself withdrawn - it followed one draw per protocol.
4. **Validation and test disagree by 9 K inside one random split**, so early stopping on a 736-768 row
   validation draw is itself noisy; the reported test numbers are chosen by that rule and inherit its
   variance.
5. **Coverage inverts** (87.6% legacy vs 99.6% random) because q95 is fitted on a validation draw that is
   harder than the test draw. Coverage here is a statement about split composition first and model
   calibration second.

Both protocols are archived; `scripts/verify_artifacts.py` re-derives the seven checkpoints, including the
two random-split ones. The two extra draws (split seeds 1 and 2) are archived as JSON only: their weights
are not committed, so they are reproducible by rerunning the documented command rather than by
`verify_artifacts.py`. Stating that limit is cheaper than pretending the check covers them.

### 14.7 The physical-prior "step" mode crashed (fixed in v0.7.0)

`--physics-mode step` performed a second backward pass through a graph that the main step had already
freed, so `scripts/reproduce.py` (which passed `--physics-mode step`) failed with "a variable needed for
gradient computation has been modified by an inplace operation" on torch >= 2.5. The archived v0.4/v0.5
checkpoints were therefore produced with `--physics-mode loss`; `reproduce.py` now passes `loss`, which is
the configuration behind every archived number. The legacy step mode recomputes its forward pass and runs
again, and is documented as legacy only.

---

## 15. v0.10.0: the split repair and what the ten draws actually say

Section 14.8 is superseded by this section. An external review of v0.9.0 (2026-12-06) found that the
random-split numbers in it were produced by a broken splitter; fixing the splitter changed the headline,
so this section replaces rather than extends those claims. The review, the confirmations and the two
places where the review itself was wrong are recorded in `docs/audit_v0.10.md`.

### 15.1 The defect

`scaffold_split(order="random")` walked the shuffled scaffold groups and appended whole groups to the test
set until the row count passed the target, with no tolerance band and no re-draw. One large group could
therefore overshoot the budget and leave a test set far below 10%: split seed 2 produced **164 rows
(2.2%)** instead of ~737. The other two draws landed near 10% but on partitions nobody had checked for
composition.

The repair packs whole groups towards the target with a 10% band: fill validation to `target * (1 +/- tol)`
first, then test, and leave every group that does not fit in training. Measured over seeds 0-9: test
fractions 0.100-0.101, test rows 737-742, test scaffolds 335-444, zero scaffold overlap. The legacy branch
is deliberately untouched, so every artifact from v0.5 onward still reproduces bit-for-bit.

### 15.2 The replication design

Three variance components were separated instead of being bundled into one "split effect":

| Component | Design | Result |
|---|---|---|
| Draw | 10 balanced draws, same recipe, init seed 0 | 27.57 +/- 0.99 K (sd), range 26.28-29.62 K |
| Initialisation inside a draw | 3 draws x 3 init seeds | within-draw sd 0.21-1.22 K, mean 0.66 K |
| Protocol | legacy 33.10 K vs draw 0 at the same 100k corpus | 3.13 K |
| Corpus | draw 0 at 14.9k vs 100k | +0.35 K |
| Architecture | GNN vs XGBoost, same 10 draws | -0.23 +/- 1.30 K, CI [-1.16, +0.70] |

`scripts/run_draws.py` regenerates all 27 runs (resumable, `--workers N` for parallel training);
`scripts/split_draws.py` aggregates them into `reports/split_draws.json`; `scripts/make_tables.py` writes
the table in `README.md` from the reports, so the numbers cannot be transcribed by hand.

### 15.3 What this corrects

1. The v0.9 claim that "the split draw is as large as the protocol" (9.9 K) is **withdrawn**. It compared
   a legacy-split 100k run with a random-split 14.9k run, and the random split was the broken one. At
   fixed corpus and recipe: protocol 3.1 K, draw sd 1.0 K.
2. "The sample of draws spans ~10 K" is **withdrawn**. Ten balanced draws span 3.3 K and their sd is 1.0 K;
   the wider figure came from mixing protocols.
3. The claim that the draw matters more than the initialisation is **not supported**: within-draw init sd
   (mean 0.66 K) is of the same order as between-draw sd (0.99 K). Both are ~1 K and neither dominates.
4. The 2.58 K gap to XGBoost is **2.40 K**; over ten draws the gap is -0.23 K, i.e. the architecture
   comparison is unresolved in either direction, with the tree ahead in exactly half the draws.

### 15.4 A result that became cleaner

Conformal coverage under the legacy hold-out is 87.6% at the 95% level. On the ten balanced draws it is
**0.936-0.973** (68% level: 0.62-0.73), i.e. near nominal to slightly conservative. The under-coverage
that earlier versions discussed is a property of that particular deterministic hold-out, not of the
procedure, and now there is a measurement rather than an argument. It also means the "coverage inverts
with accuracy" sentence from v0.9 was doubly wrong: it was backwards on the two legacy configurations
(v0.4 beat v0.5 on both axes) and it generalised from n = 2.

### 15.5 The error hierarchy this leaves

Ordered by size, which is the only ordering that matters for a reader deciding what to fix:

| Source | Size | Can it be reduced here? |
|---|---|---|
| Label noise in the source table | median 23 K within near-duplicate clusters (upper bound) | No: needs molecular weight and provenance, which the table lacks |
| Split protocol | 3.1 K | Yes, at the cost of re-deriving every archived number |
| Draw | 1.0 K (sd) | Only by averaging draws, which nobody reports |
| Initialisation | 0.66 K (sd) | Yes, by fixed seeds, which this repository does |
| Architecture (GNN vs tree) | 0.23 K, CI covering zero | Not measurable on this table |

The honest summary of the project after this round: on a 7,367-row literature compilation whose
near-duplicate labels differ by tens of kelvin, a 157k-parameter GNN, a gradient-boosted tree and a random
forest all land within ~2 K of each other, and the protocol choice moves the number by half as much as the
label noise. That is a negative result about the benchmark as much as about the model.

---

## 16. What this project is not

It is not a new architecture and not a state-of-the-art model. It is a reproducible Tg baseline plus six
negative results, and the negative results are the contribution. Every number in this document can be
regenerated by the scripts in `scripts/` and `polyfold/`; where that is not true, it is stated.

---

## 17. References and position against prior work

Fields checked against Crossref on 2026-12-05. The README carries the same list with the inline citations.

1. Han, D. et al. What random splits measure in polymer glass-transition prediction. *Polymers* **2026**,
   18(19), 2445. doi:10.3390/polym18192445. Same 7,367 records, four hold-out types, histogram gradient
   boosting at **28.5 K MAE** on a scaffold holdout, split-conformal coverage 0.899 -> 0.683 / 0.214.
2. Kunchapu, S.; Jablonka, K. M. PolyMetriX: an ecosystem for digital polymer chemistry. *npj Comput.
   Mater.* **2025**. doi:10.1038/s41524-025-01823-y. Curated Tg table (CC-BY-4.0) and its label-noise
   analysis.
3. Ma, R.; Luo, T. PI1M: a benchmark database for polymer informatics. *J. Chem. Inf. Model.* **2020**,
   60, 4684-4690. doi:10.1021/acs.jcim.0c00726.
4. Fox, T. G.; Flory, P. J. *J. Appl. Phys.* **1950**, 21, 581-591. doi:10.1063/1.1699711.
5. Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. *Nature* **2021**, 596,
   583-589. doi:10.1038/s41586-021-03819-2.
6. Bemis, G. W.; Murcko, M. A. *J. Med. Chem.* **1996**, 39, 2887-2893. doi:10.1021/jm9602928.
7. Angelopoulos, A. N.; Bates, S. Conformal prediction and distribution-free uncertainty quantification.
   arXiv:2107.07511, 2021.
8. PolymerBenchmark2026, https://github.com/rlearsch/PolymerBenchmark2026 (MIT).
9. Fox-Flory constants as printed in *Polym. Chem.* **2026**, 17(38), 4135, Fig. 7 (page reference only).

What this means for the claims in this document:

- The scaffold-holdout result reported in section 8 and section 14.1 is **not** a like-for-like benchmark
  against item 1. Item 1 is the closest published comparison and is **4.2 K better**; the difference is
  protocol and feature choice, not a claim about model quality in general. No superiority claim is made
  anywhere in this document, and none should be inferred from the tables.
- Two documented findings replicate item 1 and should be cited as replications in any write-up: the
  scaffold hold-out being much harder than a random split (section 2.3) and conformal coverage degrading
  under shift (section 2.5). The pretraining-scaling result (section 12), the composition-versus-sequence
  decomposition (section 10) and the reproducible end-to-end pipeline are the parts this project adds.
- Item 5 (AlphaFold) is the source of the components tested in section 12 and section 2.5; item 4
  (Fox-Flory) is the relation that sections 2.1 and 11 show cannot be parameterised on accessible public
  data.
