"""IRC perturbations, constituent-level substructure and ParT's response to them (WP3d)."""
from pathlib import Path

import numpy as np
import pytest

from jetsae import inputs, irc, observables

ROOT = Path(__file__).resolve().parent.parent
weights = ROOT / "models" / "ParT_kin.pt"


def massive_jets(n=32, maxlen=128, seed=0, mass=irc.PION_MASS):
    """Collimated jets of pions around eta = 0.3, phi = 1.0 (photons for one particle in three)."""
    rng = np.random.default_rng(seed)
    p4 = np.zeros((n, 4, maxlen))
    mask = np.zeros((n, maxlen), dtype=np.float32)
    for i in range(n):
        k = rng.integers(5, 60)
        pt = np.sort(rng.exponential(20, k))[::-1] + 0.5
        eta = 0.3 + rng.normal(0, 0.2, k)
        phi = 1.0 + rng.normal(0, 0.2, k)
        m = np.where(rng.random(k) < 1 / 3, 0.0, mass)
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        p4[i, :, :k] = [px, py, pz, np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)]
        mask[i, :k] = 1
    return p4, mask


def masses(p4):
    return np.sqrt(np.clip(p4[:, 3] ** 2 - (p4[:, :3] ** 2).sum(1), 0, None))


@pytest.mark.parametrize("mass", ["scale", "keep"])
def test_exact_split_leaves_efps_and_adds_one_particle(mass):
    # Massless parents: both mass modes are exact splits and every EFP is unchanged.
    p4, mask = massive_jets(mass=0.0)
    p4s, masks, ok = irc.collinear_split(p4, mask, z=0.5, mass=mass)
    assert ok.all() and (masks.sum(-1) == mask.sum(-1) + 1).all()
    e0, _ = observables.efps(p4, mask, dmax=5)
    e1, _ = observables.efps(p4s, masks, dmax=5)
    np.testing.assert_allclose(e1, e0, rtol=1e-10)


def test_exact_split_of_massive_particles():
    p4, mask = massive_jets()
    e0, _ = observables.efps(p4, mask, dmax=5)
    hard = (np.hypot(p4[:, 0], p4[:, 1]) * mask).argmax(1)
    rows = np.arange(len(mask))
    parent = p4[rows, :, hard]
    n = mask.sum(1).astype(int)
    # scale: exact 4-momentum split, EFPs unchanged to float precision.
    s, ms, _ = irc.collinear_split(p4, mask, z=0.5, mass="scale")
    np.testing.assert_allclose((s * ms[:, None]).sum(-1), (p4 * mask[:, None]).sum(-1), rtol=1e-12)
    np.testing.assert_allclose(observables.efps(s, ms, dmax=5)[0], e0, rtol=1e-10)
    # keep: each daughter has the parent's rest mass, jet 3-momentum conserved.
    k, mk, _ = irc.collinear_split(p4, mask, z=0.5, mass="keep")
    for d in (k[rows, :, hard], k[rows, :, n]):
        np.testing.assert_allclose(masses(d[:, :, None])[:, 0], masses(parent[:, :, None])[:, 0], atol=1e-9)
    np.testing.assert_allclose((k * mk[:, None]).sum(-1)[:, :3], (p4 * mask[:, None]).sum(-1)[:, :3], rtol=1e-12)
    # The EFPs use rapidity, which moves by O(m^2 / pT^2) when a daughter keeps the parent's mass
    # at half its momentum: not float-exact, but bounded by that scale.
    rel = np.abs(observables.efps(k, mk, dmax=5)[0] / e0 - 1).max(1)
    bound = 10 * (irc.PION_MASS / (0.5 * np.hypot(parent[:, 0], parent[:, 1]))) ** 2
    assert (rel <= bound + 1e-10).all()


@pytest.mark.parametrize("mass", ["scale", "keep"])
def test_near_collinear_split_keeps_daughter_masses(mass):
    p4, mask = massive_jets()
    hard = (np.hypot(p4[:, 0], p4[:, 1]) * mask).argmax(1)
    rows = np.arange(len(mask))
    m = masses(p4[rows, :, hard][:, :, None])[:, 0]
    s, ms, _ = irc.collinear_split(p4, mask, z=0.5, angle=1e-2, mass=mass)
    want = 0.5 * m if mass == "scale" else m
    n = mask.sum(1).astype(int)
    for d in (s[rows, :, hard], s[rows, :, n]):
        np.testing.assert_allclose(masses(d[:, :, None])[:, 0], want, atol=1e-6)
    # the transverse momentum of the jet is conserved at any angle
    np.testing.assert_allclose((s * ms[:, None]).sum(-1)[:, :2], (p4 * mask[:, None]).sum(-1)[:, :2], rtol=1e-12)


@pytest.mark.parametrize("m", [0.0, irc.PION_MASS])
def test_soft_emission_adds_one_particle_with_given_momentum(m):
    p4, mask = massive_jets()
    e_jet = inputs.jet_axis(p4, mask)["energy"]
    s, ms, ok = irc.soft_emission(p4, mask, energy_fraction=1e-5, rng=np.random.default_rng(3), mass=m)
    assert ok.all() and (ms.sum(-1) == mask.sum(-1) + 1).all()
    n = mask.sum(1).astype(int)
    new = s[np.arange(len(n)), :, n]
    np.testing.assert_allclose(np.linalg.norm(new[:, :3], axis=1), 1e-5 * e_jet, rtol=1e-10)
    np.testing.assert_allclose(masses(new[:, :, None])[:, 0], m, atol=1e-7)
    # same seed -> same direction for another fraction and mass
    s2, _, _ = irc.soft_emission(p4, mask, energy_fraction=1e-2, rng=np.random.default_rng(3), mass=0.0)
    d1, d2 = new[:, :3], s2[np.arange(len(n)), :3, n]
    np.testing.assert_allclose(d1 / np.linalg.norm(d1, axis=1, keepdims=True),
                               d2 / np.linalg.norm(d2, axis=1, keepdims=True), atol=1e-12)


def test_ptd_is_collinear_unsafe_and_infrared_safe():
    p4, mask = massive_jets()
    ptd0 = observables.basic(p4, mask)["ptd"]
    for mass in ("scale", "keep"):
        s, ms, _ = irc.collinear_split(p4, mask, z=0.5, mass=mass)
        assert (np.abs(observables.basic(s, ms)["ptd"] / ptd0 - 1) > 1e-3).all()
    resp = []
    for f in (1e-2, 1e-3, 1e-4, 1e-5):
        s, ms, _ = irc.soft_emission(p4, mask, energy_fraction=f, rng=np.random.default_rng(1))
        resp.append(np.abs(observables.basic(s, ms)["ptd"] - ptd0).mean())
    resp = np.array(resp)
    assert (np.diff(resp) < 0).all()
    assert resp[-1] / resp[0] < 1e-2  # linear in f: 1e-3 over this range


def test_permutation_changes_nothing_physical():
    p4, mask = massive_jets()
    s, ms, ok = irc.permute_constituents(p4, mask, rng=np.random.default_rng(0))
    assert ok.all() and (ms == mask).all()
    assert not np.allclose(s, p4)
    np.testing.assert_allclose(np.sort(s, axis=-1), np.sort(p4, axis=-1))
    np.testing.assert_allclose(observables.efps(s, ms, dmax=4)[0], observables.efps(p4, mask, dmax=4)[0],
                               rtol=1e-10)


def test_substructure_is_irc_safe_and_matches_simple_cases():
    pytest.importorskip("torch")
    p4, mask = massive_jets(mass=0.0)
    ref = observables.substructure(p4, mask)
    assert (ref["tau2"] <= ref["tau1"] + 1e-12).all() and (ref["tau3"] <= ref["tau2"] + 1e-12).all()
    assert (ref["sdmass"] <= observables.basic(p4, mask)["mass"] + 1e-9).all()
    for p, m in (irc.collinear_split(p4, mask, z=0.5, mass="scale")[:2],
                 irc.permute_constituents(p4, mask, rng=np.random.default_rng(0))[:2]):
        out = observables.substructure(p, m)
        for k in ref:
            np.testing.assert_allclose(out[k], ref[k], rtol=1e-9, atol=1e-12)
    soft = observables.substructure(*irc.soft_emission(p4, mask, 1e-7, rng=np.random.default_rng(0))[:2])
    for k in ref:
        np.testing.assert_allclose(soft[k], ref[k], rtol=1e-4, atol=1e-8)
    # two particles: soft drop keeps both if z > 0.1, else the harder one (massless: 0); tau1 by hand
    two = np.zeros((2, 4, 4))
    mask2 = np.zeros((2, 4), dtype=np.float32)
    for row, (a, b) in enumerate([(100.0, 30.0), (100.0, 5.0)]):
        two[row, :, 0] = [a, 0, 0, a]
        two[row, :, 1] = [b * np.cos(0.3), b * np.sin(0.3), 0, b]
        mask2[row, :2] = 1
    out = observables.substructure(two, mask2)
    m_full = observables.basic(two, mask2)["mass"]
    np.testing.assert_allclose(out["sdmass"], [m_full[0], 0.0], atol=1e-9)
    assert (out["tau2"] == 0).all()
    axis = two[:, :, :2].sum(-1)
    aphi = np.arctan2(axis[:, 1], axis[:, 0])  # the axis is at rapidity 0, like both particles
    tau1 = np.array([(100 * abs(aphi[r]) + b * abs(0.3 - aphi[r])) / (0.8 * (100 + b))
                     for r, b in enumerate((30.0, 5.0))])
    np.testing.assert_allclose(out["tau1"], tau1, rtol=1e-9)


@pytest.mark.skipif(not weights.exists(), reason="run scripts/get_part_models.sh first")
@pytest.mark.parametrize("mass", ["scale", "keep"])
def test_part_pair_features_finite_for_exactly_collinear_daughters(mass):
    import torch
    from weaver.nn.model.ParticleTransformer import pairwise_lv_fts

    from jetsae.model import load_part, run

    p4, mask = massive_jets(16)
    s, ms, _ = irc.collinear_split(p4, mask, z=0.5, mass=mass)
    _, v, m = inputs.build_inputs(s, ms, "kin")
    n = mask.sum(1).astype(int)
    hard = (np.hypot(p4[:, 0], p4[:, 1]) * mask).argmax(1)
    rows = np.arange(len(n))
    xi = torch.from_numpy(v[rows, :, hard][:, :, None])
    xj = torch.from_numpy(v[rows, :, n][:, :, None])
    fts = pairwise_lv_fts(xi, xj)  # lnkt, lnz, lndelta, lnm2
    assert torch.isfinite(fts).all()
    if mass == "scale":
        # the daughters are exactly collinear in float32 too: Delta R = 0, clamped by weaver's eps
        assert torch.allclose(fts[:, 2], torch.full_like(fts[:, 2], np.log(1e-8)))
    model = load_part("kin", ROOT / "models")
    pair_out = {}
    h = model.pair_embed.register_forward_hook(lambda mod, i, o: pair_out.setdefault("u", o))
    logits, _ = run(model, *inputs.build_inputs(s, ms, "kin"))
    h.remove()
    assert torch.isfinite(pair_out["u"]).all() and np.isfinite(logits).all()


@pytest.mark.skipif(not weights.exists(), reason="run scripts/get_part_models.sh first")
def test_permutation_leaves_part_logits_unchanged():
    from jetsae.model import load_part, run

    model = load_part("kin", ROOT / "models")
    p4, mask = massive_jets(16)
    logits, _ = run(model, *inputs.build_inputs(p4, mask, "kin"))
    s, ms, _ = irc.permute_constituents(p4, mask, rng=np.random.default_rng(0))
    lp, _ = run(model, *inputs.build_inputs(s, ms, "kin"))
    np.testing.assert_allclose(lp, logits, atol=1e-4)


def test_efps_torch_matches_energyflow():
    pytest.importorskip("torch")
    p4, mask = massive_jets(8)
    a, sa = observables.efps(p4, mask, dmax=5)
    b, sb = observables.efps_torch(p4, mask, dmax=5, chunk=3)
    assert (sa == sb).all()
    np.testing.assert_allclose(b, a, rtol=1e-9)


def _extra_tracking(p4, mask):
    """EXTRA_BRANCHES-like arrays; part_d0val carries px so that moves can be traced."""
    from jetsae.inputs import EXTRA_BRANCHES
    ex = {k: np.zeros_like(mask, dtype=np.float64) for k in EXTRA_BRANCHES}
    ex["part_d0val"] = p4[:, 0].copy()
    ex["part_isChargedHadron"] = (mask > 0).astype(float)
    ex["part_charge"] = np.where(mask > 0, 1.0, 0.0)
    return ex


def test_perturbations_carry_the_non_kinematic_inputs():
    rng = np.random.default_rng(0)
    n, P = 6, 10
    p4 = np.zeros((n, 4, P))
    mask = np.zeros((n, P), dtype=np.float32)
    for j in range(n):
        k = rng.integers(3, P - 1)
        mom = rng.normal(size=(3, k)) * 10
        p4[j, :3, :k], p4[j, 3, :k] = mom, np.sqrt((mom ** 2).sum(0) + 0.0195)
        mask[j, :k] = 1
    ex = _extra_tracking(p4, mask)
    nreal = mask.sum(1).astype(int)
    rows = np.arange(n)
    # collinear: both daughters inherit the parent's extras, and the random draws do not depend on extra
    a = irc.collinear_split(p4, mask, which="random", rng=np.random.default_rng(1))
    b = irc.collinear_split(p4, mask, which="random", rng=np.random.default_rng(1), extra=ex)
    np.testing.assert_array_equal(a[0], b[0])
    parent = np.argmax(np.isclose(b[0][:, 0], 0.5 * p4[:, 0]) & (mask > 0), axis=1)
    for k, v in b[3].items():
        np.testing.assert_array_equal(v[rows, nreal], ex[k][rows, parent])
        np.testing.assert_array_equal(np.delete(v, nreal, axis=1)[:, :P - 1], np.delete(ex[k], nreal, axis=1)[:, :P - 1])
    # soft: a photon with no charge or track
    s = irc.soft_emission(p4, mask, rng=np.random.default_rng(2), extra=ex)
    for k, v in s[3].items():
        assert np.all(v[rows, nreal] == (1.0 if k == "part_isPhoton" else 0.0)), k
    # permutation: extras move with their particles
    q = irc.permute_constituents(p4, mask, rng=np.random.default_rng(3), extra=ex)
    np.testing.assert_array_equal(q[3]["part_d0val"], q[0][:, 0])
