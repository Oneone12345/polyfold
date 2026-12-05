"""Smoke tests: shapes, imports and the invariants the README relies on.

These do not check accuracy (that needs the 70 MB dataset). They check that the
graph construction, conditioning, recycling and split logic are wired correctly.
"""

import numpy as np
import pytest
import torch

from polyfold import chem
from polyfold.data import COND_DIM, collate, make_dataset
from polyfold.model import LOGVAR_MAX, LOGVAR_MIN, PolyFold
from polyfold.realdata import clean, scaffold_split


def test_feature_dimensions_are_stable():
    # Changing these silently invalidates every checkpoint in reports/.
    assert chem.ATOM_DIM == 34
    assert chem.BOND_DIM == 5


def test_single_repeat_unit_graph():
    g = chem.polymer_from_smiles("*CC(c1ccccc1)*")
    assert g.num_nodes == 10  # 8 heavy atoms + 2 port dummies
    assert g.x.shape[1] == chem.ATOM_DIM
    assert g.edge_type.max().item() < chem.BOND_DIM
    assert g.count("C") == 8


def test_port_closure_is_periodic():
    g = chem.polymer_from_smiles("*CC*")
    # two ring-closure edges of type 4 (periodic), one in each direction
    assert int((g.edge_type == 4).sum().item()) == 2


def test_condition_vector_shape_and_mask_bit():
    samples = make_dataset(8, seed=0)
    batch = collate(samples)
    assert batch["cond"].shape == (8, COND_DIM)
    # the last column is the "n was provided" mask; synthetic samples carry n
    assert batch["cond"][:, -1].min().item() == 1.0


def test_forward_recycling_rounds_and_logvar_bounds():
    samples = make_dataset(6, seed=1)
    batch = collate(samples)
    model = PolyFold(hidden=16, layers=2, recycle=2)
    out = model(batch)["rounds"]
    assert set(out) == {"tg", "rho"}
    assert len(out["tg"]) == 3  # recycle + 1
    mu, logvar = out["tg"][-1]
    assert mu.shape == (6,)
    assert logvar.min().item() >= LOGVAR_MIN
    assert logvar.max().item() <= LOGVAR_MAX


def test_cleaning_drops_out_of_range_and_duplicates():
    rows = [
        ("*CC*", 200.0),
        ("*CC*", 210.0),      # duplicate canonical form
        ("*CCCC*", 5000.0),   # out of range
        ("not-a-smiles", 300.0),
        ("*CCC*", 300.0),
    ]
    kept, stats = clean(rows)
    assert len(kept) == 2
    assert stats.duplicates == 1
    assert stats.bad_value >= 1
    assert stats.unparsable >= 1
    # the duplicate pair must be merged to its median, not to the first value
    assert dict(kept)["*CC*"] == pytest.approx(205.0)


def test_scaffold_split_has_no_overlap():
    """Real invariants on the real 7,367-row table, over ten seeds.

    The old version of this test only checked row conservation and determinism, so a
    split with the same scaffold on both sides - or with a collapsed 164-row test set -
    passed. This is the regression test for the greedy-splitter bug.
    """
    from polyfold.realdata import load_tg, murcko_key

    data, _ = clean(load_tg("data/raw/polybench_Tg.csv"))
    if len(data) < 7000:  # data table not present in this checkout
        pytest.skip("full Tg table not available")

    for seed in range(10):
        tr, va, te, info = scaffold_split(data, seed=seed, order="random")
        tr_scaf = {murcko_key(s) for s, _ in tr}
        te_scaf = {murcko_key(s) for s, _ in te}
        assert tr_scaf & te_scaf == set(), f"scaffold overlap between train and test, seed {seed}"
        assert info["test_seen_in_train"] == 0
        assert len(tr) + len(va) + len(te) == len(data)
        assert 0.08 <= len(te) / len(data) <= 0.12, f"seed {seed}: {len(te)} test rows"

    # determinism for a fixed seed
    tr2, _, te2, _ = scaffold_split(data, seed=0, order="random")
    tr1, _, te1, _ = scaffold_split(data, seed=0, order="random")
    assert [s for s, _ in tr1] == [s for s, _ in tr2]
    assert [s for s, _ in te1] == [s for s, _ in te2]


def test_legacy_split_is_reproducible():
    rows = [(s, 300.0) for s in ["*CC*", "*CCC*", "*c1ccccc1*", "*CCc1ccccc1*", "*CO*", "*CN*"]]
    a = scaffold_split(rows, seed=0, order="legacy")
    b = scaffold_split(rows, seed=1, order="legacy")
    assert [s for s, _ in a[0]] == [s for s, _ in b[0]]  # seed must not affect legacy


def test_gaussian_nll_prefers_confident_correct_predictions():
    from polyfold.train import gaussian_nll

    y = torch.tensor([1.0, 1.0])
    good = gaussian_nll(torch.tensor([1.0, 1.0]), torch.tensor([-2.0, -2.0]), y).mean()
    bad = gaussian_nll(torch.tensor([0.0, 0.0]), torch.tensor([-2.0, -2.0]), y).mean()
    assert good.item() < bad.item()


@pytest.mark.parametrize("level", [0.68, 0.95])
def test_conformal_quantile_applies_finite_sample_correction(level):
    from polyfold.calibration import conformal_quantile, coverage

    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    mu = np.zeros_like(y)
    sigma = np.ones_like(y)
    r = np.abs(y[:250] - mu[:250]) / sigma[:250]
    q = conformal_quantile(y[:250], mu[:250], sigma[:250], level)
    cov = coverage(y[250:], mu[250:], sigma[250:], q, level)

    assert 0.0 <= cov <= 1.0
    # conservative finite-sample correction: q is at least the naive quantile
    assert q >= np.quantile(r, level) - 1e-9
    # and never wildly above it for n = 250
    assert q <= np.max(r) + 1e-9


def test_conformal_quantile_grows_with_level():
    from polyfold.calibration import conformal_quantile

    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    mu = np.zeros_like(y)
    sigma = np.ones_like(y)
    q68 = conformal_quantile(y[:200], mu[:200], sigma[:200], 0.68)
    q95 = conformal_quantile(y[:200], mu[:200], sigma[:200], 0.95)
    assert q68 < q95
