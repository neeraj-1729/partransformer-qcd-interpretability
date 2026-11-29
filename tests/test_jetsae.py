from pathlib import Path

import numpy as np
import pytest

from jetsae import inputs, irc, observables

ROOT = Path(__file__).resolve().parent.parent


def toy_jets(n=64, maxlen=128, seed=0):
    """Random collimated massless jets around eta = 0.3, phi = 1.0."""
    rng = np.random.default_rng(seed)
    p4 = np.zeros((n, 4, maxlen))
    mask = np.zeros((n, maxlen), dtype=np.float32)
    for i in range(n):
        k = rng.integers(5, 60)
        pt = np.sort(rng.exponential(20, k))[::-1] + 0.5
        eta = 0.3 + rng.normal(0, 0.2, k)
        phi = 1.0 + rng.normal(0, 0.2, k)
        p4[i, :, :k] = [pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), pt * np.cosh(eta)]
        mask[i, :k] = 1
    return p4, mask


def test_preprocessing_matches_weaver():
    """Real-particle slots must equal weaver 0.4's _clip + _repeat_pad path.
    Padded slots differ (weaver tiles particles across the batch) but are
    masked; test_part_is_permutation_and_padding_invariant covers them."""
    ak = pytest.importorskip("awkward")
    tools = pytest.importorskip("weaver.utils.data.tools")
    p4, mask = toy_jets()
    raw = inputs.raw_particle_vars(p4, mask, inputs.jet_axis(p4, mask))
    n = mask.sum(-1).astype(int)
    ours, _, _ = inputs.build_inputs(p4, mask, "kin")
    for vi, (name, centre, scale, lo, hi) in enumerate(inputs.KIN_FEATURES):
        jag = ak.Array([raw[name][i, :n[i]] for i in range(len(n))])
        if centre is not None:
            jag = tools._clip((jag - centre) * scale, lo, hi)
        ref = ak.to_numpy(tools._repeat_pad(jag, 128))
        real = mask > 0
        np.testing.assert_allclose(ours[:, vi][real], ref[real], atol=1e-5)


def test_collinear_split_conserves_jet_and_efps():
    p4, mask = toy_jets(32)
    p4s, masks, ok = irc.collinear_split(p4, mask, z=0.3)
    assert ok.all() and (masks.sum(-1) == mask.sum(-1) + 1).all()
    np.testing.assert_allclose((p4s * masks[:, None]).sum(-1), (p4 * mask[:, None]).sum(-1), rtol=1e-12)
    e0, _ = observables.efps(p4, mask, dmax=4)
    e1, _ = observables.efps(p4s, masks, dmax=4)
    np.testing.assert_allclose(e1, e0, rtol=1e-8)


def test_soft_emission_effect_vanishes():
    p4, mask = toy_jets(32)
    e0, _ = observables.efps(p4, mask, dmax=3)
    deltas = []
    for eps in (1e-2, 1e-4, 1e-6):
        p4s, masks, ok = irc.soft_emission(p4, mask, energy_fraction=eps, rng=np.random.default_rng(1))
        e1, _ = observables.efps(p4s, masks, dmax=3)
        deltas.append(np.abs(e1 / e0 - 1).max())
    assert deltas[0] > deltas[1] > deltas[2] and deltas[2] < 1e-4


@pytest.mark.parametrize("aux_k,resample,gao", [(0, 0, False), (16, 0, False), (0, 10, False), (16, 0, True)])
def test_sae_recovers_planted_dictionary(aux_k, resample, gao):
    torch = pytest.importorskip("torch")
    from jetsae.sae import encode_numpy, fraction_variance_unexplained, train_sae

    rng = np.random.default_rng(0)
    d, m, k, n = 32, 64, 3, 20000
    D = rng.normal(size=(m, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    codes = np.zeros((n, m))
    for i in range(n):
        codes[i, rng.choice(m, k, replace=False)] = rng.uniform(0.5, 2.0, k)
    X = codes @ D
    model = train_sae(X, n_latents=128, k=k, epochs=60, batch_size=512, lr=3e-3, log=lambda *_: None, aux_k=aux_k,
                      resample_every=resample, resample_until=30, aux_relu=gao, grad_project=gao,
                      init_from_data=gao, adam_eps=6.25e-10 if gao else 1e-8)
    assert fraction_variance_unexplained(model, X) < 0.1
    learned = model.dec.weight.detach().numpy().T  # (latents, d)
    cos = np.abs(D @ learned.T).max(1)
    assert np.median(cos) > 0.9


def test_sae_float16_input_matches_float32():
    torch = pytest.importorskip("torch")
    from jetsae.sae import train_sae

    X = np.random.default_rng(0).normal(1.0, 2.0, size=(3000, 16)).astype(np.float16)
    a, b = (train_sae(x, n_latents=32, k=4, epochs=2, batch_size=256, log=lambda *_: None)
            for x in (X.astype(np.float32), X))
    assert np.allclose(a.norm_mean, b.norm_mean, rtol=1e-5, atol=1e-6) and np.isclose(a.norm_scale, b.norm_scale, rtol=1e-5)
    assert all(torch.allclose(u, v, atol=1e-4) for u, v in zip(a.state_dict().values(), b.state_dict().values()))


weights = ROOT / "models" / "ParT_kin.pt"


@pytest.mark.skipif(not weights.exists(), reason="run scripts/get_part_models.sh first")
def test_part_is_permutation_and_padding_invariant():
    from jetsae.model import load_part, run

    model = load_part("kin", ROOT / "models")
    p4, mask = toy_jets(16)
    f, v, m = inputs.build_inputs(p4, mask, "kin")
    logits, _ = run(model, f, v, m)
    # zero padding instead of wrap padding
    logits_zero, _ = run(model, f * m, v * m, m)
    np.testing.assert_allclose(logits_zero, logits, atol=1e-4)
    # reverse the order of real particles
    p4r, maskr = p4.copy(), mask.copy()
    for i in range(len(mask)):
        k = int(mask[i].sum())
        p4r[i, :, :k] = p4[i, :, :k][:, ::-1]
    lr, _ = run(model, *inputs.build_inputs(p4r, maskr, "kin"))
    np.testing.assert_allclose(lr, logits, atol=1e-4)


@pytest.mark.skipif(not weights.exists(), reason="run scripts/get_part_models.sh first")
def test_live_norm_channels_select_by_gain():
    import torch
    from jetsae.model import live_norm_channels

    gain = torch.load(weights, map_location="cpu", weights_only=True)["mod.norm.weight"].abs().numpy()
    live = live_norm_channels("kin", ROOT / "models", 1e-2)
    assert np.all(np.diff(live) > 0) and np.all(gain[live] > 1e-2)
    assert np.all(np.delete(gain, live) <= 1e-2)


def _criteria_fdr():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import criteria_fdr
    return criteria_fdr


def test_bh_and_matched_p():
    fdr = _criteria_fdr()
    # Benjamini-Hochberg, worked example: thresholds 0.01, 0.02, ..., 0.05 for m = 5 at q = 0.05
    p = np.array([0.012, 0.001, 0.5, 0.03, 0.035])
    assert fdr.bh(p).tolist() == [True, True, False, True, True]
    assert fdr.bh(p, dependence=True).tolist() == [False, True, False, False, False]
    # matched pool p-value: (1 + #{>= observed}) / (M + 1) over the M frequency-nearest pool latents
    pf = np.array([1e-3, 1.1e-3, 1e-2, 1e-1])
    ps = np.array([0.5, 0.1, 0.9, 0.9])
    pv, m = fdr.matched_p(np.array([1e-3]), np.array([0.3]), pf, ps, m=2)
    assert m.tolist() == [2] and pv[0] == pytest.approx(2 / 3)


def test_sequential_null_p_is_valid():
    # under the null (observed exchangeable with the draws) P(p <= alpha) <= alpha
    fdr = _criteria_fdr()

    class Fake:
        def stats(self, chunks, dirs):
            return chunks.random(len(dirs)), None

    import torch
    rng = np.random.default_rng(0)
    ps = [fdr.null_i(Fake(), rng, rng.random(), torch.eye(4), rng)[0] for _ in range(2000)]
    assert np.mean(np.array(ps) <= 0.05) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 2000)
    assert min(ps) >= 1 / 500


def test_newcombe_ci():
    # Newcombe (1998), Table II example (a): 56/70 vs 48/80, difference 0.2, method 10 CI 0.0524 to 0.3339
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import population
    d, lo, hi = population.newcombe(56, 70, 48, 80)
    assert d == pytest.approx(0.2) and lo == pytest.approx(0.0524, abs=1e-4) and hi == pytest.approx(0.3339, abs=1e-4)
