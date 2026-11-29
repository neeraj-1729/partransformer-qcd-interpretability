"""Constituent-mass variants of JetClass jets (WP3g, PLAN.md section 5).

Every variant keeps each constituent's 3-momentum and changes only its energy,
E = sqrt(|p|^2 + m^2), so pT, eta and phi are unchanged and only the mass (and
through it the energy) moves. Truth PID flags from the files are used only to
select particles.
"""
import numpy as np

PION_MASS = 0.13957

VARIANTS = ["massless", "muons_massless", "pion_mass", "permuted_mass"]


def momentum(p4):
    """|p| of every slot, p4: (N, 4, P) [px, py, pz, E]."""
    return np.sqrt(p4[:, 0] ** 2 + p4[:, 1] ** 2 + p4[:, 2] ** 2)


def mass(p4):
    """Constituent masses (N, P), sqrt(max(E^2 - |p|^2, 0))."""
    return np.sqrt(np.clip(p4[:, 3] ** 2 - momentum(p4) ** 2, 0, None))


def with_mass(p4, mask, m, select=None):
    """Copy of p4 with E = sqrt(|p|^2 + m^2) on real (and, if given, selected) slots; m broadcastable to (N, P)."""
    out = p4.copy()
    sel = mask > 0 if select is None else (mask > 0) & select
    e = np.sqrt(momentum(p4) ** 2 + np.broadcast_to(m, sel.shape) ** 2)
    out[:, 3] = np.where(sel, e, p4[:, 3])
    return out


def permuted_masses(p4, mask, rng):
    """Masses shuffled at random among the real constituents of each jet (same set of masses per jet)."""
    m = mass(p4)
    out = np.zeros_like(m)
    n = (mask > 0).sum(1)
    for j in range(len(m)):
        k = int(n[j])
        real = np.flatnonzero(mask[j] > 0)  # real slots are the first k in JetClass, but do not rely on it
        out[j, real] = m[j, real][rng.permutation(k)]
    return out


def variant(p4, mask, name, extra=None, rng=None):
    """4-vectors of one registered mass variant; extra: raw EXTRA_BRANCHES (needed for PID selections)."""
    if name == "none":
        return p4
    if name == "massless":
        return with_mass(p4, mask, 0.0)
    if name == "muons_massless":
        return with_mass(p4, mask, 0.0, select=extra["part_isMuon"] > 0.5)
    if name == "pion_mass":
        return with_mass(p4, mask, PION_MASS, select=extra["part_isChargedHadron"] > 0.5)
    if name == "permuted_mass":
        return with_mass(p4, mask, permuted_masses(p4, mask, rng))
    raise ValueError(name)
