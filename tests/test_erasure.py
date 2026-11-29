from pathlib import Path

import numpy as np
import pytest

from jetsae import erasure

ROOT = Path(__file__).resolve().parent.parent


def toy_concept_data(n=20000, d=16, seed=0):
    """Correlated features carrying a 4-class concept and a continuous one."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    cont = rng.normal(size=n)
    mix = rng.normal(size=(d, d))
    x = rng.normal(size=(n, d)) @ mix
    x[:, :4] += 2.0 * np.eye(4)[labels] @ rng.normal(size=(4, 4))
    x[:, 4] += 1.5 * cont
    return x, labels, cont


def test_leace_zeroes_cross_covariance_and_is_idempotent():
    x, labels, cont = toy_concept_data()
    z = np.column_stack([np.eye(4)[labels], cont])
    m = erasure.Moments(x.shape[1])
    m.add_rows(x)
    e = erasure.leace(m, z, svd_tol=1e-9)
    assert e.rank == 4  # 3 for the one-hot (sums to 1) + 1 continuous
    r = e(x)
    xc, zc = r - r.mean(0), z - z.mean(0)
    assert np.abs(xc.T @ zc / len(x)).max() < 1e-8
    np.testing.assert_allclose(e(r), r, atol=1e-9)
    np.testing.assert_allclose(r.mean(0), x.mean(0), atol=1e-9)


def test_probe_at_chance_after_erasure():
    x, labels, _ = toy_concept_data()
    m = erasure.Moments(x.shape[1])
    m.add_rows(x)
    before, chance = erasure.probe_score(x, labels, categorical=True)
    after, _ = erasure.probe_score(erasure.leace(m, np.eye(4)[labels])(x), labels, categorical=True)
    assert before > 0.9 and after < chance + 0.02


def test_group_moments_match_row_moments():
    # Tokens grouped into jets sharing one concept value: the per-group sums give
    # the same Sigma_xx and Sigma_xz as treating every token as a row.
    rng = np.random.default_rng(1)
    sizes = rng.integers(1, 30, 500)
    x = rng.normal(size=(sizes.sum(), 8)) + np.repeat(rng.normal(size=(500, 8)), sizes, axis=0)
    z = rng.normal(size=(500, 3))
    owner = np.repeat(np.arange(500), sizes)
    grouped = erasure.Moments(8)
    for chunk in np.array_split(np.arange(500), 4):
        rows = np.isin(owner, chunk)
        sums = np.stack([x[owner == g].sum(0) for g in chunk])
        grouped.add_groups(sums, sizes[chunk], x[rows].T @ x[rows])
    flat = erasure.Moments(8)
    flat.add_rows(x)
    zt = z[owner]
    np.testing.assert_allclose(grouped.cov_xx(), flat.cov_xx(), atol=1e-10)
    np.testing.assert_allclose(grouped.cov_xz(z), flat.cov_xz(zt), atol=1e-10)
    np.testing.assert_allclose(flat.cov_xz(zt), (x - x.mean(0)).T @ (zt - zt.mean(0)) / len(x), atol=1e-10)


def test_between_null_lives_in_between_group_directions():
    # Jet-level variation only in the first two dimensions; tokens add isotropic noise.
    rng = np.random.default_rng(2)
    sizes = rng.integers(5, 40, 2000)
    jet = np.zeros((2000, 6))
    jet[:, :2] = rng.normal(size=(2000, 2)) * 3
    x = np.repeat(jet, sizes, axis=0) + rng.normal(size=(sizes.sum(), 6))
    owner = np.repeat(np.arange(2000), sizes)
    m = erasure.Moments(6)
    m.add_groups(np.stack([np.bincount(owner, x[:, j]) for j in range(6)], 1), sizes, x.T @ x)
    e = erasure.random_eraser(m, 2, np.random.default_rng(0))
    # r(x) = x - (x - mu) A removes components along the row space of A
    # (W+ U in feature space): almost entirely dims 0-1.
    U = np.linalg.svd(e.A.T, full_matrices=False)[0][:, :2]
    assert np.linalg.norm(U[:2]) ** 2 > 1.9  # of a maximum of 2
    # Groups of one row: B = Sigma_xx, so the null is uniform over the whitened support.
    flat = erasure.Moments(6)
    flat.add_rows(x)
    np.testing.assert_allclose(flat.between_cov(), flat.cov_xx(), atol=1e-10)


def test_random_eraser_rank_and_idempotence():
    x, _, _ = toy_concept_data()
    m = erasure.Moments(x.shape[1])
    m.add_rows(x)
    e = erasure.random_eraser(m, 5, np.random.default_rng(0))
    r = e(x)
    assert e.rank == 5
    np.testing.assert_allclose(e(r), r, atol=1e-8)
    # Five whitened directions removed: the covariance loses exactly rank 5.
    s = np.linalg.svd(np.cov(r.T), compute_uv=False)
    assert (s > 1e-8 * s[0]).sum() == x.shape[1] - 5


def test_matches_reference_leace():
    ce = pytest.importorskip("concept_erasure")
    torch = pytest.importorskip("torch")
    x, labels, cont = toy_concept_data()
    z = np.column_stack([np.eye(4)[labels], cont])
    m = erasure.Moments(x.shape[1])
    m.add_rows(x)
    ours = erasure.leace(m, z)(x)
    zs = m.standardise_z(z)
    fitter = ce.LeaceFitter.fit(torch.from_numpy(x), torch.from_numpy(zs), shrinkage=False,
                                constrain_cov_trace=False)
    ref = fitter.eraser(torch.from_numpy(x)).numpy()
    # The reference normalises covariances by n - 1 instead of n; the factor cancels in W P W+.
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_quantile_bins_equal_population():
    v = np.random.default_rng(0).exponential(size=10000)
    oh = erasure.one_hot_bins(v, erasure.quantile_edges(v, 20))
    assert oh.shape == (10000, 20)
    np.testing.assert_allclose(oh.mean(0), 0.05, atol=0.002)


weights = ROOT / "models" / "ParT_kin.pt"


@pytest.mark.skipif(not weights.exists(), reason="run scripts/get_part_models.sh first")
@pytest.mark.parametrize("hook", ["blocks.7", "cls_blocks.1", "norm"])
def test_forward_from_matches_full_model(hook):
    torch = pytest.importorskip("torch")
    from test_jetsae import toy_jets

    from jetsae import inputs
    from jetsae.model import forward_from, load_part, run

    model = load_part("kin", ROOT / "models")
    p4, mask = toy_jets(24)
    f, v, m = inputs.build_inputs(p4, mask, "kin")
    logits, acts = run(model, f, v, m, record=[hook], pool_particles=False)
    out = forward_from(model, hook, torch.from_numpy(acts[hook]), torch.from_numpy(mask == 0))
    np.testing.assert_allclose(out.numpy(), logits, atol=1e-4)
