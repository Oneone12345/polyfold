# Third-party notices

The MIT licence in [LICENSE](LICENSE) covers the code in this repository only.
Datasets, checkpoints derived from them, and upstream code are governed by their
own terms, listed below.

## Datasets

- **PolyBench26 / PolyMetriX curated tables** (`data/raw/polybench_Tg.csv`,
  `data/raw/polybench_chemprop.csv`): CC-BY-4.0, from the PolyMetriX release,
  https://github.com/lamalab-org/PolyMetriX. **These two files are redistributed
  in this repository** under CC-BY-4.0; the licence, the SHA-256 digests and the
  citation requirement are in [data/ATTRIBUTION.md](data/ATTRIBUTION.md). Keep
  that attribution with any copy or derivative.
- **PI1M** (`data/raw/PI1M_v2.csv`, pretraining corpus, downloaded not committed):
  MIT, from https://github.com/RUIMINMA1996/PI1M. Reference: Ma & Luo, *J. Chem.
  Inf. Model.* 2020, 60, 4684-4690, doi:10.1021/acs.jcim.0c00726.

## Upstream code

- **PolyBenchmark2026** (split protocol reference): MIT,
  https://github.com/rlearsch/PolymerBenchmark2026.
- **PolyMetriX** (data curation and baseline reference): MIT,
  https://github.com/lamalab-org/PolyMetriX.

## Models and checkpoints

Files under `checkpoints/` are trained weights derived from the datasets above.
They are distributed under the MIT licence for the code, but any use of them
must also respect the CC-BY-4.0 terms of the underlying Tg table.
