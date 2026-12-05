# Data attribution and redistribution

The experimental data used by this repository is third-party material. It is redistributed here only for
the two files that the headline results depend on, under the terms of its original licence.

## Redistributed in this repository

| File | Rows | Size | SHA-256 | Licence |
|---|---|---|---|---|
| `raw/polybench_Tg.csv` | 7,367 | 0.53 MB | `b6d2b9f83419c94c5b24200b0288d9a7b53256931d87ffc1533c8884119a09d3` | CC-BY-4.0 |
| `raw/polybench_chemprop.csv` | 42,966 | 6.47 MB | `6f9d4d8c0cb8154a2150235569ba71f116f9bda1417303e19184e46d64a8bc46` | CC-BY-4.0 |

Source: PolyBench2026, https://github.com/rlearsch/PolymerBenchmark2026, which distributes the curated
table originally assembled by PolyMetriX, https://github.com/lamalab-org/PolyMetriX.

Attribution requirement (CC-BY-4.0): if you reuse these files, cite

- Kunchapu, S.; Jablonka, K. M. PolyMetriX: an ecosystem for digital polymer chemistry. *npj Comput.
  Mater.* 2025. doi:10.1038/s41524-025-01823-y
- Han, D. et al. What random splits measure in polymer glass-transition prediction. *Polymers* 2026,
  18(19), 2445. doi:10.3390/polym18192445 (for the benchmark protocol built on the same table)

and keep this file with any copy. The files are byte-identical to the copies used for the reported
numbers: the digests above are the ones `scripts/reproduce.py` verifies.

## Not redistributed

| File | Rows | Size | Why |
|---|---|---|---|
| `raw/PI1M_v2.csv` | 995,799 | 62.8 MB | 62.8 MB of MIT-licensed corpus; download from https://github.com/RUIMINMA1996/PI1M |
| `raw/polybench_legacy_train.csv` | 5,855 | 0.33 MB | derived slice, downloadable from the same source as the table above |

`scripts/reproduce.py` downloads the missing files and verifies their SHA-256 before training, so a clean
checkout is reproducible either way.
