import numpy as np
import pytest
import torch

from jetsae import groups


def test_physics_groups_apply_alignment_and_size_cuts():
    latents = np.arange(14)
    obs = ["mass"] * 11 + ["ptd"] * 3
    rho = [0.5] * 10 + [0.1] + [0.9] * 3
    out = groups.physics_groups(latents, obs, rho)
    assert list(out) == ["mass"]
    np.testing.assert_array_equal(out["mass"], np.arange(10))


def test_control_group_takes_largest_candidates():
    rho = np.array([0.9, 0.1, 0.8, 0.7, 0.2])
    np.testing.assert_array_equal(groups.control_group(rho, [1, 2, 3, 4], 2), [2, 3])


def test_control_size_is_median_and_guards_an_empty_config():
    assert groups.control_size(dict(a=np.arange(10), b=np.arange(20), c=np.arange(40))) == 20
    assert groups.control_size({}) == 0


def test_decide_handles_a_config_without_groups():
    d = groups.decide(dict(positive_control=dict(accuracy_loss=0.5), groups={}))
    assert d["claimed"] == [] and d["rejected"] == [] and not d["calibrated"]


def test_decide_ignores_the_exploratory_null():
    plain = groups.decide(result())
    res = result()
    res["groups"]["mass"]["exploratory_aligned_null"] = dict(pool_size=50, p_value=0.9, energy_ratio=3.0)
    assert groups.decide(res) == plain


def test_matched_null_is_disjoint_unique_and_energy_matched():
    rng = np.random.default_rng(0)
    log_e = rng.normal(size=2000)
    eligible = np.arange(2000)
    group = np.argsort(log_e)[900:950]
    for _ in range(20):
        null = groups.matched_null(group, eligible, log_e, rng)
        assert len(np.unique(null)) == len(group)
        assert not set(null) & set(group)
        assert abs(log_e[null].mean() - log_e[group].mean()) < 0.05


def test_matched_null_rejects_a_group_too_large_to_match():
    with pytest.raises(ValueError):
        groups.matched_null(np.arange(6), np.arange(10), np.zeros(10), np.random.default_rng(0))


def test_perm_p_counts_ties_against_the_observed_value():
    assert groups.perm_p(1.0, [1.0, 0.5, 0.2, 0.1]) == pytest.approx(2 / 5)
    assert groups.perm_p(2.0, np.zeros(999)) == pytest.approx(0.001)


def test_bh_step_up():
    p = dict(a=0.001, b=0.02, c=0.03, d=0.5)
    assert groups.bh(p, 0.05) == {"a", "b", "c"}
    assert groups.bh(dict(a=0.04, b=0.06), 0.05) == set()


def test_group_delta_matches_dense_decoding():
    torch.manual_seed(0)
    L, k, T, C = 40, 4, 25, 8
    dec = torch.randn(L, C)
    z = torch.rand(T, L)
    val, idx = z.topk(k, dim=1)
    val[0, 0] = 0.0
    member = torch.zeros(L, dtype=torch.bool)
    member[::3] = True
    sparse = torch.zeros(T, L).scatter(1, idx, val)
    expected = 2.5 * (sparse * member) @ dec
    got = groups.group_delta(idx, val, member, dec, 2.5)
    assert torch.allclose(got, expected, atol=1e-5)


def result(phi=0.5, eta=0.5, pos=0.3, ratio=1.0, p_mass=0.001, p_ptd=0.4):
    g = lambda kind, p, r=1.0: dict(kind=kind, p_value=p, energy_ratio=r)  # noqa: E731
    return dict(positive_control=dict(accuracy_loss=pos),
                groups=dict(mass=g("physics", p_mass, ratio), ptd=g("physics", p_ptd),
                            control_jet_phi=g("negative", phi), control_jet_eta=g("negative", eta)))


def test_decide_claims_only_rejected_matched_groups():
    d = groups.decide(result())
    assert d["pipeline_ok"] and d["calibrated"] and d["claimed"] == ["mass"]


@pytest.mark.parametrize("kw", [dict(phi=0.05), dict(eta=0.01), dict(pos=0.05), dict(ratio=1.3), dict(ratio=0.7)])
def test_decide_withholds_claims_when_a_rule_fails(kw):
    d = groups.decide(result(**kw))
    assert d["claimed"] == [] and d["rejected"] == ["mass"]


# --- SAE seeds (WP3e) ---

def test_seed_zero_keeps_the_wp3c_names():
    assert groups.result_name(1024, 8) == groups.result_name(1024, 8, 0) == "L1024_k8"
    assert groups.result_name(4096, 16, 2) == "L4096_k16_s2"
    assert groups.null_stream(1024, 8, "mass") == "L1024_k8_mass"
    assert groups.null_stream(1024, 8, "mass", 1) == "L1024_k8_mass_s1"
    assert groups.sae_file("blocks.7", 4096, 32, 1) == "kin_blocks.7_L4096_k32_s1.pt"
    assert str(groups.labels_file("crit", "lab", "blocks.7", 1024, 8)) == "crit/blocks.7_L1024_k8.csv"
    assert str(groups.labels_file("crit", "lab", "blocks.7", 1024, 8, 2)) == "lab/blocks.7_L1024_k8_s2.csv"


def test_parse_result_name_round_trips_and_skips_other_files():
    for L, k, s in [(1024, 8, 0), (4096, 32, 2)]:
        assert groups.parse_result_name(groups.result_name(L, k, s)) == (L, k, s)
    for stem in ("decision", "decision_s1", "L1024_k8.tmp", "L1024_k8_s1.tmp"):
        assert groups.parse_result_name(stem) is None


def _decision(claimed, ok=True, cal=True):
    return dict(pipeline_ok=ok, calibrated=cal, claimed=claimed, rejected=claimed, poorly_matched=[])


def test_cross_seed_needs_two_of_three_and_ignores_failed_seeds():
    dec = {0: _decision(["mass", "tau2"]), 1: _decision(["mass"]), 2: _decision(["tau2", "width"], cal=False)}
    tested = {0: {"mass", "tau2", "width"}, 1: {"mass", "tau2"}, 2: {"mass", "tau2", "width"}}
    out = groups.cross_seed(dec, tested)
    assert out["mass"]["claimed"] == [0, 1] and out["mass"]["replicated"]
    assert out["tau2"]["claimed"] == [0] and not out["tau2"]["replicated"]  # seed 2 failed rule 2
    assert out["width"]["claimed"] == [] and out["width"]["tested"] == [0, 2]


def test_cross_seed_does_not_count_an_untested_group():
    # a group below the size cut is not tested in that seed and cannot be claimed there
    dec = {0: _decision(["ptd"]), 1: _decision(["ptd"]), 2: _decision([])}
    out = groups.cross_seed(dec, {0: {"ptd"}, 1: set(), 2: {"ptd"}})
    assert out["ptd"]["claimed"] == [0] and not out["ptd"]["replicated"]


def test_subspace_overlap_limits():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(128, 10))
    assert groups.subspace_overlap(a, a @ rng.normal(size=(10, 10))) == pytest.approx(1.0)
    assert groups.subspace_overlap(a, np.hstack([a, rng.normal(size=(128, 5))])) == pytest.approx(1.0)
    q, _ = np.linalg.qr(rng.normal(size=(128, 20)))
    assert groups.subspace_overlap(q[:, :10], q[:, 10:]) == pytest.approx(0.0, abs=1e-12)
    null = [groups.subspace_overlap(rng.normal(size=(128, 10)), rng.normal(size=(128, 20))) for _ in range(200)]
    assert np.mean(null) == pytest.approx(20 / 128, rel=0.1)
    full = rng.normal(size=(128, 200))
    assert groups.subspace_overlap(full, rng.normal(size=(128, 150))) == pytest.approx(1.0)


def test_partner_fraction_and_overlap_null():
    rng = np.random.default_rng(1)
    b = rng.normal(size=(128, 8))
    a = np.hstack([-2 * b[:, :3], rng.normal(size=(128, 1))])
    assert groups.partner_fraction(a, b) == pytest.approx(0.75)
    dec = rng.normal(size=(128, 50))
    null = groups.overlap_null(dec, dec, np.arange(50), np.arange(25, 50), 5, 7, 20, np.random.default_rng(0))
    assert null.shape == (20,) and np.all((null >= 0) & (null <= 1))


def _result(seed, p_mass):
    g = lambda kind, p: dict(kind=kind, size=10, accuracy_loss=0.01, p_value=p, energy_ratio=1.0,
                             null=dict(mean=0.0, std=0.0, q95=0.0, max=0.0))
    return dict(seed=seed, base_accuracy=0.75, n_eval_jets=10, n_null=999,
                positive_control=dict(accuracy_after=0.2, accuracy_loss=0.55),
                groups=dict(mass=g("physics", p_mass), control_jet_phi=g("negative", 0.5),
                            control_jet_eta=g("negative", 0.5)))


def test_rules_script_reads_only_the_requested_sae_seed(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parent.parent / "scripts" / "group_ablation_rules.py"
    (tmp_path / "L1024_k8.json").write_text(json.dumps(_result(0, 0.001)))
    (tmp_path / "L1024_k8_s1.json").write_text(json.dumps(_result(1, 0.5)))
    for seed, name, claimed in [(0, "decision.json", ["mass"]), (1, "decision_s1.json", [])]:
        subprocess.run([sys.executable, str(script), str(tmp_path), "--sae-seed", str(seed)], check=True,
                       capture_output=True)
        d = json.loads((tmp_path / name).read_text())
        assert list(d) == ["L1024_k8" if seed == 0 else "L1024_k8_s1"] and d[list(d)[0]]["claimed"] == claimed
    (tmp_path / "L4096_k16_s2.json").write_text(json.dumps(_result(1, 0.5)))  # seed in the file disagrees
    r = subprocess.run([sys.executable, str(script), str(tmp_path), "--sae-seed", "2"], capture_output=True)
    assert r.returncode != 0
