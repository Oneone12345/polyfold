# Data sources and field reference

Every file is read-only input and is **not** modified in place. The two tables that carry the headline
results (`raw/polybench_Tg.csv`, `raw/polybench_chemprop.csv`) are committed to this repository under
CC-BY-4.0 - see [ATTRIBUTION.md](ATTRIBUTION.md) for the licence, the digests and the citation
requirement. The large corpus and the derived slice are downloaded by `scripts/reproduce.py`. Cleaning
happens in `polyfold/realdata.py` and never overwrites the source.

| File | Content | Rows | Size | Source |
|---|---|---|---|---|
| `raw/polybench_Tg.csv` | experimental glass transition temperature | 7,367 | 0.53 MB | [rlearsch/PolymerBenchmark2026](https://github.com/rlearsch/PolymerBenchmark2026) |
| `raw/polybench_legacy_train.csv` | electron affinity (DFT) | 5,855 | 0.33 MB | same |
| `raw/polybench_chemprop.csv` | copolymer EA/IP (alternating / random / block) | 42,966 | 6.47 MB | same |
| `raw/PI1M_v2.csv` | unlabelled polymer SMILES corpus (with SA Score) | 995,799 | 62.78 MB | [RUIMINMA1996/PI1M](https://github.com/RUIMINMA1996/PI1M) (MIT) |

`polymers.csv` is the small hand-written seed set used by the synthetic-data experiments in
`polyfold/train.py`; it is not used for any headline result.

## Fields

**polybench_Tg.csv**: `smiles` (repeat-unit SMILES with exactly two `[*]` ports), `Tg_K`
(**kelvin**, range 134.15-768.15).

**polybench_legacy_train.csv**: `SMILES`, `EA (eV)`.

**polybench_chemprop.csv**: `poly_id`, `poly_type` (alternating / random / block), `comp`, `fracA`,
`fracB`, `EA (eV)`, `IP (eV)`, `EA vs SHE (eV)`, `IP vs SHE (eV)`, `monoA`, `monoB`.

The design is a saturated factorial: 6,138 monomer pairs x 3 compositions (0.25/0.5/0.75) x
{block, random}, plus 6,138 alternating rows at 1:1 only = 42,966 rows. Alternating appears **only** at
`fracA = 0.5`, and every `(pair, composition, type)` cell holds exactly one observation.

**PI1M_v2.csv**: `SMILES`, `SA Score` (synthetic accessibility). No property labels, so it can only be
used for self-supervised pretraining.

## Three known defects in the data

1. **No degree of polymerisation or molecular weight.** The Tg table carries only structure and value, so
   the `1/n` term of Fox-Flory is unusable on real data. This is the single largest limitation of the
   project; see DESIGN.md section 11 for what was searched.
2. **No measurement method** (DSC / DMA / computed). Systematic offsets between methods reach 10 K.
3. **Already deduplicated upstream.** 7,367 rows correspond to 7,367 unique canonical SMILES with zero
   replicates, so the noise floor cannot be estimated from the data itself.

## Downloading (for restricted networks)

`scripts/reproduce.py` downloads and verifies SHA-256. On networks where `raw.githubusercontent.com` and
`cdn.jsdelivr.net` fail the TLS handshake, these endpoints work:

- small files: `api.github.com/repos/{owner}/{repo}/contents/{path}` with header
  `Accept: application/vnd.github.raw`
- large files: `https://ghfast.top/https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}`

Note that the PI1M repository's default branch is **master**, not `main`; using `main` returns 404.
