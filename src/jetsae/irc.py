"""Infrared and collinear perturbations of jet constituents.

An IRC-safe observable is unchanged when a particle is split into two exactly
collinear particles, and when a particle of vanishing energy is added. The
functions here apply those operations to padded constituent 4-vectors so
the response of any network quantity (logits, activations, SAE latents) can
be measured as the perturbation is taken to zero. `permute_constituents`
reorders the real particles, which changes nothing physical; the response
to it is the float-error noise floor of a quantity (WP3d, PLAN.md section 5).
"""
import numpy as np

from .inputs import jet_axis

PION_MASS = 0.13957  # GeV, charged pion


# Non-kinematic inputs of an added soft particle (a photon); every other EXTRA_BRANCHES entry is 0.
SOFT_EXTRA = {"part_isPhoton": 1.0}


def _first_free_slot(mask):
    n = mask.sum(-1).astype(int)
    ok = n < mask.shape[-1]
    return n, ok


def _mass(p):
    """Rest mass of (M, 4) 4-vectors, 0 where E^2 < |p|^2 by rounding."""
    return np.sqrt(np.clip(p[:, 3] ** 2 - (p[:, :3] ** 2).sum(1), 0, None))


def _with_mass(p3, m):
    """(M, 4) 4-vectors from (M, 3) momenta and rest masses m."""
    return np.concatenate([p3, np.sqrt((p3 ** 2).sum(1) + m ** 2)[:, None]], axis=1)


def collinear_split(p4, mask, z=0.5, which="hardest", angle=0.0, rng=None, mass="scale", extra=None):
    """Split one constituent per jet into momentum fractions z and 1 - z.

    mass="scale": exact 4-momentum split, daughters z p and (1 - z) p (rest
    masses z m and (1 - z) m); at angle 0 this conserves the jet 4-vector.
    mass="keep": daughter 3-momenta z p and (1 - z) p, each with the parent's
    rest mass m, E recomputed from the momentum; jet momentum is conserved and
    the jet energy rises by O(m^2 / |p|).

    A non-zero angle moves the daughters apart in pseudorapidity by
    angle * (1 - z) and -angle * z at fixed pT, phi and daughter rest mass,
    for near-collinear tests. Jets already at the padding length are returned
    unchanged and flagged False in the third return value.

    extra (optional, the raw EXTRA_BRANCHES arrays of ParT_full): both daughters inherit the
    parent's charge, PID flags and track parameters; then a fourth value, the new extra, is
    returned. The random draws do not depend on it.
    """
    if mass not in ("scale", "keep"):
        raise ValueError(f"mass must be 'scale' or 'keep', not {mass!r}")
    rng = np.random.default_rng() if rng is None else rng
    p4, mask = p4.copy(), mask.copy()
    n, ok = _first_free_slot(mask)
    rows = np.nonzero(ok)[0]
    if which == "hardest":
        pt = np.hypot(p4[:, 0], p4[:, 1]) * mask
        idx = pt.argmax(-1)
    else:
        idx = (rng.random(len(mask)) * np.maximum(n, 1)).astype(int)
    parent = p4[rows, :, idx[rows]]
    m = _mass(parent)
    m1, m2 = (z * m, (1 - z) * m) if mass == "scale" else (m, m)
    if mass == "scale" and not angle:
        d1, d2 = z * parent, (1 - z) * parent
    else:
        d1, d2 = _with_mass(z * parent[:, :3], m1), _with_mass((1 - z) * parent[:, :3], m2)
    if angle:
        d1 = _shift_eta(d1, angle * (1 - z), m1)
        d2 = _shift_eta(d2, -angle * z, m2)
    p4[rows, :, idx[rows]] = d1
    p4[rows, :, n[rows]] = d2
    mask[rows, n[rows]] = 1
    if extra is not None:
        ex = {k: v.copy() for k, v in extra.items()}
        for v in ex.values():
            v[rows, n[rows]] = v[rows, idx[rows]]
        return p4, mask, ok, ex
    return p4, mask, ok


def _shift_eta(p, deta, m=None):
    """Move particles by deta in pseudorapidity at fixed pT, phi and rest mass m (default 0)."""
    pt = np.hypot(p[:, 0], p[:, 1])
    eta = np.arcsinh(p[:, 2] / pt) + deta
    phi = np.arctan2(p[:, 1], p[:, 0])
    p3 = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=1)
    return _with_mass(p3, np.zeros(len(p)) if m is None else m)


def soft_emission(p4, mask, energy_fraction=1e-3, max_dr=0.8, rng=None, mass=0.0, extra=None):
    """Add one particle per jet, uniformly distributed in a disc of radius max_dr
    (in eta, phi) around the jet axis.

    mass = 0: massless, energy = fraction * jet energy.
    mass > 0: |p| = fraction * jet energy and E = sqrt(|p|^2 + mass^2), so that
    the particle exists for fractions whose energy would be below its mass.
    Directions depend only on the rng state, so the same seed gives the same
    direction per jet for every fraction and mass.
    """
    rng = np.random.default_rng() if rng is None else rng
    p4, mask = p4.copy(), mask.copy()
    n, ok = _first_free_slot(mask)
    rows = np.nonzero(ok)[0]
    jet = jet_axis(p4, mask)
    r = max_dr * np.sqrt(rng.random(len(rows)))
    a = 2 * np.pi * rng.random(len(rows))
    eta = jet["eta"][rows] + r * np.cos(a)
    phi = jet["phi"][rows] + r * np.sin(a)
    p = energy_fraction * jet["energy"][rows]
    pt = p / np.cosh(eta)
    p3 = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=1)
    p4[rows, :, n[rows]] = _with_mass(p3, np.full(len(rows), float(mass))) if mass else \
        np.concatenate([p3, p[:, None]], axis=1)
    mask[rows, n[rows]] = 1
    if extra is not None:  # the new particle is a photon: no charge, no track (WP3h)
        ex = {k: v.copy() for k, v in extra.items()}
        for k, v in ex.items():
            v[rows, n[rows]] = SOFT_EXTRA.get(k, 0.0)
        return p4, mask, ok, ex
    return p4, mask, ok


def permute_constituents(p4, mask, rng=None, extra=None):
    """Randomly reorder the real particles of each jet (padded slots stay last).

    Physically nothing changes; every jet is flagged True.
    """
    rng = np.random.default_rng() if rng is None else rng
    p4 = p4.copy()
    n = mask.sum(-1).astype(int)
    P = mask.shape[-1]
    # Sort random keys with padded slots forced last: a uniform permutation of the first n slots.
    keys = np.where(np.arange(P)[None, :] < n[:, None], rng.random((len(n), P)), 2.0)
    order = np.argsort(keys, axis=1, kind="stable")
    p4 = np.take_along_axis(p4, np.broadcast_to(order[:, None, :], p4.shape), axis=-1)
    if extra is not None:
        ex = {k: np.take_along_axis(v, order, axis=-1) for k, v in extra.items()}
        return p4, mask.copy(), np.ones(len(n), dtype=bool), ex
    return p4, mask.copy(), np.ones(len(n), dtype=bool)


def bootstrap_counts(n, n_boot=1000, seed=0):
    """(n_boot, n) resample counts of n jets (each row sums to n), the same for every quantity."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, n), dtype=np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return out


def response(f, p4, mask, perturb, **kw):
    """Mean absolute change of f(p4, mask) -> (N, ...) under a perturbation,
    over jets where the perturbation could be applied."""
    p4_new, mask_new, ok = perturb(p4, mask, **kw)
    return np.abs(f(p4_new, mask_new) - f(p4, mask))[ok].mean(0)
