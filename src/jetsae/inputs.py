"""Particle Transformer inputs built from padded particle arrays.

Reproduces the preprocessing of the public ParT configs
(data/JetClass/JetClass_{kin,full}.yaml in jet-universe/particle_transformer)
without the weaver data pipeline, so that inputs can be rebuilt after the
particle content of a jet is perturbed (see `irc.py`).

Per variable, weaver applies: if a centre is given, (x - centre) * scale
clipped to [lo, hi]; otherwise no transformation. NaNs become 0. Padding
repeats the particle list ("wrap"); the mask is 0 on padded slots.
"""
import numpy as np

# (name, centre, scale, lo, hi), copied from the YAML configs.
KIN_FEATURES = [
    ("part_pt_log", 1.7, 0.7, -5, 5),
    ("part_e_log", 2.0, 0.7, -5, 5),
    ("part_logptrel", -4.7, 0.7, -5, 5),
    ("part_logerel", -4.7, 0.7, -5, 5),
    ("part_deltaR", 0.2, 4.0, -5, 5),
    ("part_deta", None, 1, -5, 5),
    ("part_dphi", None, 1, -5, 5),
]
FULL_FEATURES = KIN_FEATURES[:5] + [
    ("part_charge", None, 1, -5, 5),
    ("part_isChargedHadron", None, 1, -5, 5),
    ("part_isNeutralHadron", None, 1, -5, 5),
    ("part_isPhoton", None, 1, -5, 5),
    ("part_isElectron", None, 1, -5, 5),
    ("part_isMuon", None, 1, -5, 5),
    ("part_d0", None, 1, -5, 5),
    ("part_d0err", 0, 1, 0, 1),
    ("part_dz", None, 1, -5, 5),
    ("part_dzerr", 0, 1, 0, 1),
] + KIN_FEATURES[5:]
# kinpid = kin + charge and the five PID flags (no track displacement).
KINPID_FEATURES = KIN_FEATURES[:5] + FULL_FEATURES[5:11] + KIN_FEATURES[5:]
FEATURES = {"kin": KIN_FEATURES, "kinpid": KINPID_FEATURES, "full": FULL_FEATURES}

# Particle-level branches of the JetClass ROOT files needed beyond the 4-vectors.
EXTRA_BRANCHES = ["part_charge", "part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton",
                  "part_isElectron", "part_isMuon", "part_d0val", "part_d0err", "part_dzval", "part_dzerr"]


def jet_axis(p4, mask):
    """Jet 4-vector as the sum of its constituents. p4: (N, 4, P) [px, py, pz, E]."""
    j = (p4 * mask[:, None, :]).sum(-1)
    px, py, pz, e = j.T
    pt = np.hypot(px, py)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pz), where=pt > 0))
    phi = np.arctan2(py, px)
    return dict(pt=pt, eta=eta, phi=phi, energy=e)


def raw_particle_vars(p4, mask, jet, extra=None):
    """Unstandardised per-particle variables, (N, P) arrays keyed by name.

    `jet` gives jet_pt, jet_eta, jet_phi, jet_energy per jet (from the file, or
    from `jet_axis` when constituents have been perturbed). `extra` holds the
    raw EXTRA_BRANCHES arrays, needed only for the kinpid / full variants.
    """
    px, py, pz, e = (p4[:, i] for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = np.hypot(px, py)
        eta = np.arcsinh(pz / pt)
        phi = np.arctan2(py, px)
        jeta, jphi = jet["eta"][:, None], jet["phi"][:, None]
        # JetClass convention: deta flips sign for jets at negative eta.
        deta = np.where(jeta > 0, eta - jeta, -(eta - jeta))
        dphi = (phi - jphi + np.pi) % (2 * np.pi) - np.pi
        v = dict(
            part_pt_log=np.log(pt),
            part_e_log=np.log(e),
            part_logptrel=np.log(pt / jet["pt"][:, None]),
            part_logerel=np.log(e / jet["energy"][:, None]),
            part_deltaR=np.hypot(deta, dphi),
            part_deta=deta,
            part_dphi=dphi,
        )
    if extra is not None:
        v.update({k: extra[k] for k in EXTRA_BRANCHES[:6] + ["part_d0err", "part_dzerr"]})
        v["part_d0"] = np.tanh(extra["part_d0val"])
        v["part_dz"] = np.tanh(extra["part_dzval"])
    return v


def standardise(x, centre, scale, lo, hi):
    if centre is not None:
        x = np.clip((x - centre) * scale, lo, hi)
    return np.nan_to_num(x, nan=0.0)


def wrap_pad(a, mask):
    """Replace padded slots by repeating the real particles, as weaver does."""
    n = mask.sum(-1).astype(int)
    idx = np.arange(a.shape[-1])[None, :] % np.maximum(n, 1)[:, None]
    out = np.take_along_axis(a, np.broadcast_to(idx, a.shape) if a.ndim == 2 else
                             np.broadcast_to(idx[:, None, :], a.shape), axis=-1)
    out[n == 0] = 0
    return out


def build_inputs(p4, mask, variant="kin", jet=None, extra=None):
    """Return (features, vectors, mask) float32 arrays shaped (N, C, P) for ParT.

    p4: (N, 4, P) constituent [px, py, pz, E], zero on padded slots.
    mask: (N, P), 1 for real particles.
    """
    mask = mask.astype(np.float32)
    if jet is None:
        jet = jet_axis(p4, mask)
    raw = raw_particle_vars(p4, mask, jet, extra)
    feats = np.stack([standardise(raw[n], c, s, lo, hi) for n, c, s, lo, hi in FEATURES[variant]], axis=1)
    feats = wrap_pad(feats * mask[:, None, :], mask).astype(np.float32)
    vectors = wrap_pad(p4 * mask[:, None, :], mask).astype(np.float32)
    return feats, vectors, mask[:, None, :]
