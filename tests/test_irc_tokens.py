import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import irc_tokens as it  # noqa: E402
from jetsae.sae import TopKSAE  # noqa: E402


def _jets(n=20, p=30, seed=0):
    rng = np.random.default_rng(seed)
    p4 = np.zeros((n, 4, p))
    mask = np.zeros((n, p), dtype=np.float32)
    for j in range(n):
        k = rng.integers(5, p - 1)
        pt = rng.exponential(20, k) + 1
        eta = 0.3 + rng.normal(0, 0.2, k)
        phi = 1.0 + rng.normal(0, 0.2, k)
        m = rng.choice([0.0, 0.13957, 0.49368], size=k)
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        p4[j, :, :k] = [px, py, pz, np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)]
        mask[j, :k] = 1
    return p4, mask


def test_split_puts_daughters_in_the_parent_slot_and_the_first_free_slot():
    p4, mask = _jets()
    p4s, ms, ok, parent, d2 = it.split_jets(p4, mask)
    assert ok.all()
    rows = np.arange(len(p4))
    np.testing.assert_allclose(p4s[rows, :3, parent], 0.5 * p4[rows, :3, parent])
    np.testing.assert_allclose(p4s[rows, :3, d2], 0.5 * p4[rows, :3, parent])
    assert np.all(ms[rows, d2] == 1) and np.all(ms.sum(1) == mask.sum(1) + 1)
    pt = np.hypot(p4[:, 0], p4[:, 1]) * mask
    assert np.array_equal(parent, pt.argmax(1))


def test_daughter_inputs_equal_the_parents_except_pt_and_energy():
    p4, mask = _jets()
    p4s, ms, ok, parent, d2 = it.split_jets(p4, mask)
    c = it.feature_check(p4, mask, p4s, ms, parent, d2)
    for tag in ("d1", "d2"):
        for name in ("part_deta", "part_dphi", "part_deltaR", "part_pt_log", "part_logptrel"):
            assert c[f"{tag}_{name}"] < 1e-9, (tag, name, c[f"{tag}_{name}"])
        # energy: halved up to the keep-mode mass term, log(E/2) vs log(sqrt(p^2/4 + m^2))
        assert c[f"{tag}_part_e_log"] < 1e-2 and c[f"{tag}_part_logerel"] < 1e-2
    for name in ("part_deta", "part_dphi", "part_deltaR", "part_pt_log", "part_e_log", "part_logptrel"):
        assert c[f"spectator_{name}"] < 1e-9
    assert c["spectator_part_logerel"] < 1e-3  # the jet energy rises by O(m^2 / p) in keep mode


def _identity_sae(d=4):
    sae = TopKSAE(d, d, d)
    with torch.no_grad():
        sae.enc.weight.copy_(torch.eye(d))
        sae.enc.bias.zero_()
        sae.b_dec.zero_()
    sae.norm_mean, sae.norm_scale = torch.zeros(d), 1.0
    return sae


def test_accumulator_scores_a_linear_latent_as_additive():
    sae = _identity_sae()
    b, P = 300, 3
    rng = np.random.default_rng(0)
    clean = torch.from_numpy(rng.random((b, P, 4)) + 0.1).float()
    pert = clean.clone()
    pert[:, 0] = clean[:, 0] / 2  # daughter 1 in the parent slot
    pert[:, 2] = clean[:, 0] / 2  # daughter 2 in slot 2 (padding in the clean jet)
    real = torch.zeros(b, P, dtype=torch.bool)
    real[:, :2] = True
    acc = it.Accumulator(4, "cpu")
    acc.add(sae, clean, pert, real, torch.zeros(b, dtype=torch.long), torch.full((b,), 2))
    s = acc.numpy()
    A, C, S = it.ratios(s)
    np.testing.assert_allclose(A, 0, atol=1e-6)
    np.testing.assert_allclose(C, 0.5, atol=1e-6)
    np.testing.assert_allclose(S, 0, atol=1e-6)
    assert list(it.classify(A, C, S, s["n_parent"])) == ["additive"] * 4
    assert s["n_tok"] == 2 * b


def test_classify_thresholds_and_min_jets():
    A = np.array([0.05, 0.5, 0.5, 0.05, 0.05])
    C = np.array([0.5, 0.05, 0.5, 0.05, 0.05])
    S = np.array([0.05, 0.05, 0.05, 0.5, 0.05])
    n = np.array([500, 500, 500, 500, 199])
    assert list(it.classify(A, C, S, n)) == ["additive", "copying", "neither", "neither", "unclassified"]
