"""WP4 3d mass-removal nulls (WP4_CONTROLS.md); jetsae.masses is unchanged.

muons_pion_mass: muons get the charged-pion mass, everything else unchanged (3-momenta kept).
matched_momentum_null: every particle keeps its mass and takes the energy of the `massless`
variant, E' = |p|; its 3-momentum is rescaled along its direction to |p'| = sqrt(|p|^2 - m^2).
Particles with |p| < m are left unchanged (none should have |p| <= m: E' = |p| would need m = 0).
"""
import numpy as np

from . import masses

VARIANTS = ["muons_pion_mass", "matched_momentum_null"]


def matched_momentum_null(p4, mask):
    """(p4', fraction of real particles left unchanged because |p| < m, fraction with m > 0)."""
    p, m = masses.momentum(p4), masses.mass(p4)
    real = mask > 0
    change = real & (p >= m)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(change & (p > 0), np.sqrt(np.clip(p ** 2 - m ** 2, 0, None)) / p, 1.0)
    out = p4.copy()
    out[:, :3] = p4[:, :3] * scale[:, None, :]
    out[:, 3] = np.where(change, p, p4[:, 3])
    n = real.sum()
    return out, float((real & ~change).sum() / n), float((real & (m > 0)).sum() / n)


def variant(p4, mask, name, extra=None, rng=None):
    """jetsae.masses.variant extended by the WP4 variants (returns p4 only)."""
    if name == "muons_pion_mass":
        return masses.with_mass(p4, mask, masses.PION_MASS, select=extra["part_isMuon"] > 0.5)
    if name == "matched_momentum_null":
        return matched_momentum_null(p4, mask)[0]
    return masses.variant(p4, mask, name, extra=extra, rng=rng)
