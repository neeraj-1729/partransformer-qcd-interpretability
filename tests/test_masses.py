import numpy as np
import pytest

from jetsae import bootstrap as bs
from jetsae import irc, masses


def _jets(seed=0, n=5, p=12):
    rng = np.random.default_rng(seed)
    p4 = np.zeros((n, 4, p))
    mask = np.zeros((n, p), dtype=np.float32)
    extra = {"part_isMuon": np.zeros((n, p)), "part_isChargedHadron": np.zeros((n, p))}
    for j in range(n):
        k = rng.integers(3, p)
        mom = rng.normal(size=(3, k)) * 10
        m = rng.choice([0.0, 0.10566, 0.13957, 0.49368, 0.93827], size=k)
        p4[j, :3, :k] = mom
        p4[j, 3, :k] = np.sqrt((mom ** 2).sum(0) + m ** 2)
        mask[j, :k] = 1
        extra["part_isMuon"][j, :k] = np.isclose(m, 0.10566)
        extra["part_isChargedHadron"][j, :k] = m > 0.12
    return p4, mask, extra


@pytest.mark.parametrize("name", masses.VARIANTS)
def test_variants_keep_three_momenta_and_padding(name):
    p4, mask, extra = _jets()
    out = masses.variant(p4, mask, name, extra=extra, rng=np.random.default_rng(0))
    assert np.array_equal(out[:, :3], p4[:, :3])
    assert np.all(out.transpose(0, 2, 1)[mask == 0] == 0)
    assert np.all(out[:, 3][mask > 0] >= masses.momentum(out)[mask > 0] - 1e-9)


def test_massless_and_selected_masses():
    p4, mask, extra = _jets()
    m0 = masses.mass(p4)
    real = mask > 0
    np.testing.assert_allclose(masses.mass(masses.variant(p4, mask, "massless"))[real], 0, atol=1e-6)
    mu = masses.mass(masses.variant(p4, mask, "muons_massless", extra=extra))
    is_mu = real & (extra["part_isMuon"] > 0.5)
    np.testing.assert_allclose(mu[is_mu], 0, atol=1e-6)
    np.testing.assert_allclose(mu[real & ~is_mu], m0[real & ~is_mu], atol=1e-6)
    pi = masses.mass(masses.variant(p4, mask, "pion_mass", extra=extra))
    is_ch = real & (extra["part_isChargedHadron"] > 0.5)
    np.testing.assert_allclose(pi[is_ch], masses.PION_MASS, atol=1e-6)
    np.testing.assert_allclose(pi[real & ~is_ch], m0[real & ~is_ch], atol=1e-6)


def test_permuted_masses_keep_each_jets_set_of_masses():
    p4, mask, extra = _jets(n=20)
    m0 = masses.mass(p4)
    out = masses.mass(masses.variant(p4, mask, "permuted_mass", rng=np.random.default_rng(3)))
    moved = 0
    for j in range(len(p4)):
        real = mask[j] > 0
        np.testing.assert_allclose(np.sort(out[j, real]), np.sort(m0[j, real]), atol=1e-6)
        moved += not np.allclose(out[j, real], m0[j, real], atol=1e-6)
    assert moved > 10
    again = masses.mass(masses.variant(p4, mask, "permuted_mass", rng=np.random.default_rng(3)))
    np.testing.assert_array_equal(out, again)


def test_weighted_auc_matches_sklearn_and_repeated_samples():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    n = 400
    y = rng.random(n) < 0.3
    s = rng.normal(size=n) + y
    s[:50] = np.round(s[:50], 1)  # some ties
    one = np.ones((1, n))
    assert bs.weighted_auc(s, y, one)[0] == pytest.approx(roc_auc_score(y, s))
    counts = irc.bootstrap_counts(n, 5, seed=1).astype(np.float64)
    for b in range(5):
        idx = np.repeat(np.arange(n), counts[b].astype(int))
        assert bs.weighted_auc(s, y, counts[b:b + 1])[0] == pytest.approx(roc_auc_score(y[idx], s[idx]))


def test_weighted_accuracy_recall_and_p():
    labels = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 0])
    one = np.ones((1, 5))
    assert bs.weighted_accuracy(pred, labels, one)[0] == pytest.approx(0.6)
    np.testing.assert_allclose(bs.weighted_recall(pred, labels, one, 3)[0], [0.5, 1.0, 0.0])
    assert bs.two_sided_p(np.full(999, 0.1)) == pytest.approx(2 / 1000)
    assert bs.two_sided_p(np.r_[np.full(500, 1.0), np.full(499, -1.0)]) == 1.0


def test_two_sided_p_is_nan_without_draws():
    d = np.c_[np.full(10, np.nan), np.full(10, 0.5)]
    p = bs.two_sided_p(d)
    assert np.isnan(p[0]) and p[1] == pytest.approx(2 / 11)
