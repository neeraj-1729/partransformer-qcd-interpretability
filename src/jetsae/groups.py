"""Group ablation of SAE latents by best-aligned observable (WP3c, PLAN.md section 5).

A group is the set of eligible latents of one SAE whose best-aligned observable
is the same and whose alignment is at least `MIN_RHO`. Ablating a group subtracts
the decoded contribution of its latents from every particle token. The null is
random groups of the same size from the other eligible latents, each member drawn
from the unused latents nearest in log10 decoded energy, so a group and its null
remove about the same amount of activation variance.
"""
import re
from pathlib import Path

import numpy as np
import torch

MIN_RHO = 0.3    # minimum best |Spearman| for a latent to belong to a group
MIN_SIZE = 10    # smallest group that is tested
N_NEAR = 10      # a null member is drawn from this many nearest unused latents
ALPHA = 0.05     # negative controls: p at or below this means the config is not calibrated
Q = 0.05         # Benjamini-Hochberg level over the physics groups of one config
MIN_POS_LOSS = 0.10          # accuracy loss required from ablating every latent
ENERGY_RATIO = (0.8, 1.25)   # group energy / mean null energy required for a claim


def physics_groups(latents, observables, rho, min_rho=MIN_RHO, min_size=MIN_SIZE):
    """{observable: sorted latent indices} for groups of at least min_size aligned latents."""
    latents, observables, rho = np.asarray(latents), np.asarray(observables, dtype=object), np.asarray(rho)
    keep = rho >= min_rho
    out = {}
    for name in sorted(set(observables[keep])):
        members = np.sort(latents[keep & (observables == name)])
        if len(members) >= min_size:
            out[str(name)] = members
    return out


def control_size(physics):
    """Size of the negative-control groups: the median physics-group size, 0 if no group was tested."""
    return int(np.median([len(g) for g in physics.values()])) if physics else 0


def control_group(abs_rho, candidates, n):
    """The n candidate latents with the largest |Spearman| with a nuisance variable (ties: lower index)."""
    candidates = np.sort(np.asarray(candidates))
    order = np.argsort(-np.asarray(abs_rho)[candidates], kind="stable")
    return np.sort(candidates[order[:n]])


def matched_null(group, eligible, log_energy, rng, n_near=N_NEAR):
    """One random group: for each member, a uniform draw from the n_near unused nearest in log energy."""
    group = np.asarray(group)
    pool = np.setdiff1d(eligible, group)
    if len(pool) < len(group):
        raise ValueError(f"pool of {len(pool)} latents cannot match a group of {len(group)}")
    le = np.asarray(log_energy)[pool]
    free = np.ones(len(pool), dtype=bool)
    out = np.empty(len(group), dtype=np.int64)
    for j, m in enumerate(rng.permutation(group)):
        cand = np.flatnonzero(free)
        dist = np.abs(le[cand] - log_energy[m])
        n = min(n_near, len(cand))
        near = cand[np.argpartition(dist, n - 1)[:n]]
        pick = near[rng.integers(n)]
        free[pick] = False
        out[j] = pool[pick]
    return np.sort(out)


def perm_p(observed, null):
    """One-sided Monte Carlo p-value; ties count against the observed value."""
    null = np.asarray(null)
    return float((1 + (null >= observed).sum()) / (len(null) + 1))


def bh(pvals, q=Q):
    """Benjamini-Hochberg rejections over a dict name -> p."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m, k_max = len(names), 0
    for i, n in enumerate(names, 1):
        if pvals[n] <= q * i / m:
            k_max = i
    return set(names[:k_max])


def group_delta(idx, val, member, dec, scale):
    """Decoded contribution of the member latents, (T, C), from sparse codes idx, val of shape (T, k).

    member: boolean tensor over latents; dec: (L, C) decoder columns as rows; scale: SAE input scale.
    """
    row, col = (member[idx] & (val > 0)).nonzero(as_tuple=True)
    out = torch.zeros(len(idx), dec.shape[1], device=idx.device, dtype=dec.dtype)
    out.index_add_(0, row, (scale * val[row, col])[:, None] * dec[idx[row, col]])
    return out


def decide(res, q=Q, alpha=ALPHA, min_pos_loss=MIN_POS_LOSS, energy_ratio=ENERGY_RATIO):
    """Apply the registered rules to the results of one SAE config."""
    groups = res["groups"]
    physics = {n: g for n, g in groups.items() if g["kind"] == "physics"}
    controls = {n: g for n, g in groups.items() if g["kind"] == "negative"}
    pipeline_ok = res["positive_control"]["accuracy_loss"] >= min_pos_loss
    calibrated = bool(controls) and all(g["p_value"] > alpha for g in controls.values())
    rejected = bh({n: g["p_value"] for n, g in physics.items()}, q) if physics else set()
    matched = {n: energy_ratio[0] <= g["energy_ratio"] <= energy_ratio[1] for n, g in physics.items()}
    claimed = sorted(n for n in rejected if matched[n]) if pipeline_ok and calibrated else []
    return dict(pipeline_ok=pipeline_ok, calibrated=calibrated, rejected=sorted(rejected),
                poorly_matched=sorted(n for n, ok in matched.items() if not ok), claimed=claimed)


# --- SAE seeds (WP3e) ---------------------------------------------------------------------------------
# Seed 0 keeps the WP3c names (labels in runs/criteria, results L{L}_k{k}.json, null streams), so the WP3c
# results are reproduced unchanged; other seeds read their own labels and write suffixed results.

def result_name(L, k, seed=0):
    """Stem of the result JSON of one config and SAE seed."""
    return f"L{L}_k{k}" if seed == 0 else f"L{L}_k{k}_s{seed}"


def parse_result_name(stem):
    """(L, k, seed) from a result stem, or None if it is not one (decision files, temporaries)."""
    m = re.fullmatch(r"L(\d+)_k(\d+)(?:_s(\d+))?", stem)
    return None if m is None else (int(m[1]), int(m[2]), int(m[3] or 0))


def sae_file(hook, L, k, seed=0):
    return f"kin_{hook}_L{L}_k{k}_s{seed}.pt"


def labels_file(criteria_dir, seed_labels_dir, hook, L, k, seed=0):
    """Seed 0: the criterion (b) CSV of runs/criteria; other seeds: the seed_labels.py CSV."""
    if seed == 0:
        return Path(criteria_dir) / f"{hook}_L{L}_k{k}.csv"
    return Path(seed_labels_dir) / f"{hook}_L{L}_k{k}_s{seed}.csv"


def null_stream(L, k, name, seed=0):
    """Name hashed into the null RNG of one group; seed 0 gives the WP3c stream."""
    return f"L{L}_k{k}_{name}" if seed == 0 else f"L{L}_k{k}_{name}_s{seed}"


MIN_SEEDS = 2      # cross-seed rule: claimed in at least this many of the seeds
PARTNER_COS = 0.9  # decoder |cos| for a partner latent in another seed's group


def cross_seed(decisions, physics_names, min_seeds=MIN_SEEDS):
    """Cross-seed rule for one config.

    decisions: {seed: decide() output}; physics_names: {seed: names of the physics groups tested in that
    seed (>= MIN_SIZE latents)}. A seed failing rule 1 or 2 claims nothing (decide() already returns no
    claim then; checked again here). Returns {observable: dict(tested=[seeds], claimed=[seeds],
    n_claimed, replicated)} over every observable tested in any seed.
    """
    out = {}
    names = sorted(set().union(*physics_names.values())) if physics_names else []
    for name in names:
        tested = sorted(s for s in physics_names if name in physics_names[s])
        claimed = sorted(s for s, d in decisions.items()
                         if d["pipeline_ok"] and d["calibrated"] and name in d["claimed"] and name in physics_names[s])
        out[name] = dict(tested=tested, claimed=claimed, n_claimed=len(claimed),
                         replicated=len(claimed) >= min_seeds)
    return out


def _basis(d):
    """Orthonormal basis (C, r) of the span of the columns of d (C, n), r its numerical rank."""
    u, s, _ = np.linalg.svd(np.asarray(d, dtype=np.float64), full_matrices=False)
    return u[:, s > s[0] * max(d.shape) * np.finfo(np.float64).eps] if len(s) and s[0] > 0 else u[:, :0]


def subspace_overlap(da, db):
    """Mean squared cosine of the principal angles between the column spans of da (C, na) and db (C, nb).

    There are min(rank a, rank b) angles; 1 means one span contains the other, and two random
    subspaces of dimensions a and b in C dimensions have expected value max(a, b) / C.
    """
    qa, qb = _basis(da), _basis(db)
    r = min(qa.shape[1], qb.shape[1])
    if r == 0:
        return float("nan")
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)[:r]
    return float(np.mean(np.clip(s, 0, 1) ** 2))


def partner_fraction(da, db, threshold=PARTNER_COS):
    """Fraction of the columns of da with a column of db at |cos| > threshold."""
    a = da / np.linalg.norm(da, axis=0)
    b = db / np.linalg.norm(db, axis=0)
    return float((np.abs(a.T @ b).max(1) > threshold).mean()) if a.shape[1] and b.shape[1] else float("nan")


def overlap_null(dec_a, dec_b, elig_a, elig_b, na, nb, n_null, rng):
    """Overlaps of n_null pairs of uniformly random groups of sizes na, nb from the eligible latents of a and b."""
    return np.array([subspace_overlap(dec_a[:, rng.choice(elig_a, na, replace=False)],
                                      dec_b[:, rng.choice(elig_b, nb, replace=False)]) for _ in range(n_null)])
