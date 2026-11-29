"""Reference jet observables that SAE latents are matched against.

Two groups:
- IRC-safe: the energy flow polynomial (EFP) basis up to degree d (Komiske,
  Metodiev, Thaler, JHEP 04 (2018) 013), a linear basis for IRC-safe jet
  observables, plus mass, width, soft-drop mass and N-subjettiness ratios.
- IRC-unsafe: constituent multiplicities and pT dispersion.
"""
import numpy as np


def _ptyphi(p4, mask):
    px, py, pz, e = (p4[:, i] for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = np.hypot(px, py)
        y = 0.5 * np.log((e + pz) / (e - pz))
        phi = np.arctan2(py, px)
    return pt, y, phi


def efps(p4, mask, dmax=5, beta=1.0, n_jobs=None):
    """(N, n_efp) EFPs with degree <= dmax, hadronic measure, normalised; constant graph dropped."""
    import energyflow as ef

    s = ef.EFPSet(f"d<={dmax}", measure="hadr", beta=beta, normed=True, coords="ptyphim")
    pt, y, phi = _ptyphi(p4, mask)
    events = []
    for i in range(len(mask)):
        m = mask[i] > 0
        ev = np.stack([pt[i, m], y[i, m], phi[i, m]], axis=1)
        # Keep phi continuous across the jet (EFPs use pairwise angles only).
        ev[:, 2] = np.unwrap(ev[:, 2] - ev[0, 2]) + ev[0, 2]
        events.append(ev)
    return s.batch_compute(events, n_jobs=n_jobs)[:, 1:], s.specs[1:]


def efps_torch(p4, mask, dmax=5, beta=1.0, device="cpu", chunk=1024):
    """The EFPs of `efps` (same graphs and column order, constant graph dropped), computed
    as batched einsum contractions in torch float64, so they run on the GPU.

    z_i = pt_i / sum pt, theta_ij = (dy_ij^2 + dphi_ij^2)^(beta / 2), dphi wrapped to [-pi, pi).
    """
    import energyflow as ef
    import torch

    # Without opt_einsum, torch contracts left to right and a 5-cycle needs (J, P^4) intermediates.
    if not torch.backends.opt_einsum.is_available():
        raise ImportError("efps_torch needs opt_einsum (pip install opt_einsum)")
    s = ef.EFPSet(f"d<={dmax}", measure="hadr", beta=beta, normed=True, coords="ptyphim")
    # Each graph is a product of its connected components (at most 6 vertices for d <= 5);
    # every distinct component is contracted once per chunk.
    plans, components = [], {}
    for edges in s.graphs()[1:]:
        mult = {}
        for a, b in edges:
            key = (min(a, b), max(a, b))
            mult[key] = mult.get(key, 0) + 1
        comps = []
        for comp in _components(mult):
            letter = {v: "abcdefghijklmnop"[i] for i, v in enumerate(sorted({v for e in comp for v in e}))}
            terms = [f"Z{letter[a]}{letter[b]}" for a, b in comp] + [f"Z{c}" for c in letter.values()]
            key = (",".join(terms) + "->Z", tuple(comp[e] for e in comp))
            components.setdefault(key, len(components))
            comps.append(components[key])
        plans.append(comps)
    out = []
    for s0 in range(0, len(mask), chunk):
        m = torch.from_numpy(np.asarray(mask[s0:s0 + chunk]) > 0).to(device)
        p = max(int(m.sum(1).max()), 1)
        m = m[:, :p]
        v = torch.from_numpy(np.ascontiguousarray(np.transpose(p4[s0:s0 + chunk, :, :p], (0, 2, 1)))).to(device,
                                                                                                       torch.float64)
        pt, y, phi = _torch_ptyphi(v)
        pt = torch.where(m, pt, 0)
        y, phi = torch.where(m, y, 0), torch.where(m, phi, 0)
        z = pt / pt.sum(1, keepdim=True).clamp(min=1e-300)
        theta = _dr2(y[:, :, None], phi[:, :, None], y[:, None, :], phi[:, None, :]) ** (beta / 2)
        powers = {1: theta}
        value = [None] * len(components)
        for (eq, mults), i in components.items():
            for k in mults:
                if k not in powers:
                    powers[k] = theta ** k
            nv = eq.count(",") + 1 - len(mults)
            value[i] = torch.einsum(eq, *[powers[k] for k in mults], *([z] * nv))
        out.append(torch.stack([torch.stack([value[i] for i in comps]).prod(0) for comps in plans], 1).cpu().numpy())
    return np.concatenate(out), s.specs[1:]


def _components(mult):
    """Connected components of a multigraph given as {(a, b): multiplicity}, each as such a dict."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, b in mult:
        parent[find(a)] = find(b)
    comps = {}
    for e, k in mult.items():
        comps.setdefault(find(e[0]), {})[e] = k
    return list(comps.values())


def _torch_ptyphi(v):
    import torch

    pt = torch.hypot(v[..., 0], v[..., 1])
    e, pz = v[..., 3], v[..., 2]
    y = 0.5 * torch.log((e + pz).clamp(min=1e-300) / (e - pz).clamp(min=1e-300))
    return pt, y, torch.atan2(v[..., 1], v[..., 0])


def _dr2(y1, phi1, y2, phi2):
    import torch

    dphi = torch.remainder(phi1 - phi2 + torch.pi, 2 * torch.pi) - torch.pi
    return (y1 - y2) ** 2 + dphi ** 2


def _cluster(p4, mask, algo, snapshots=()):
    """Batched pairwise E-scheme clustering of each jet's constituents into one.

    algo "ca": d_ij = dR_ij^2 (Cambridge/Aachen); "kt": d_ij = min(pt_i, pt_j)^2 dR_ij^2,
    with no beam distance (exclusive kT, R -> infinity). p4 (J, P, 4) float64 tensor,
    mask (J, P) bool. Returns the tree (node 4-vectors (J, 2P, 4), children (J, 2P, 2),
    -1 for leaves, root index (J,)) and, for each n in `snapshots`, the 4-vectors (J, P, 4)
    and mask (J, P) of the slots left when n remain (all particles if a jet has <= n).
    """
    import torch

    J, P, _ = p4.shape
    dev = p4.device
    ar = torch.arange(J, device=dev)
    nodes = torch.zeros(J, 2 * P, 4, dtype=p4.dtype, device=dev)
    nodes[:, :P] = p4 * mask[..., None]
    children = torch.full((J, 2 * P, 2), -1, dtype=torch.long, device=dev)
    slot_node = torch.arange(P, device=dev).expand(J, P).clone()
    vec = nodes[:, :P].clone()
    active = mask.clone()
    count = active.sum(1)
    root = torch.zeros(J, dtype=torch.long, device=dev)  # a single particle is its own root (slot 0)
    inf = torch.tensor(float("inf"), dtype=p4.dtype, device=dev)

    def dist(va, vb):
        pa, ya, fa = _torch_ptyphi(va)
        pb, yb, fb = _torch_ptyphi(vb)
        d = _dr2(ya, fa, yb, fb)
        return d if algo == "ca" else torch.minimum(pa, pb) ** 2 * d

    D = dist(vec[:, :, None], vec[:, None, :])
    pair_ok = active[:, :, None] & active[:, None, :] & ~torch.eye(P, dtype=torch.bool, device=dev)
    D = torch.where(pair_ok, D, inf)
    snaps = {n: (vec.clone(), active.clone()) for n in snapshots}
    for step in range(P - 1):
        go = count >= 2
        if not go.any():
            break
        k = D.reshape(J, -1).argmin(1)
        i, j = k // P, k % P
        rows = ar[go]
        i, j = i[go], j[go]
        new = vec[rows, i] + vec[rows, j]
        node_id = P + step
        nodes[rows, node_id] = new
        children[rows, node_id, 0] = slot_node[rows, i]
        children[rows, node_id, 1] = slot_node[rows, j]
        slot_node[rows, i] = node_id
        root[rows] = node_id
        vec[rows, i] = new
        vec[rows, j] = 0
        active[rows, j] = False
        count[rows] -= 1
        d_new = dist(new[:, None], vec[rows])
        d_new = torch.where(active[rows], d_new, inf)
        d_new[torch.arange(len(rows), device=dev), i] = inf
        D[rows, i] = d_new
        D[rows, :, i] = d_new
        D[rows, j] = inf
        D[rows, :, j] = inf
        for n in snapshots:
            hit = rows[count[rows] == n]
            if len(hit):
                snaps[n][0][hit] = vec[hit]
                snaps[n][1][hit] = active[hit]
    return nodes, children, root, snaps


def _soft_drop_mass(nodes, children, root, zcut, beta, R0):
    import torch

    J = len(root)
    ar = torch.arange(J, device=root.device)
    node = root.clone()
    done = torch.zeros(J, dtype=torch.bool, device=root.device)
    for _ in range(nodes.shape[1]):
        left, right = children[ar, node, 0], children[ar, node, 1]
        done |= left < 0
        if done.all():
            break
        lv, rv = nodes[ar, left.clamp(min=0)], nodes[ar, right.clamp(min=0)]
        pl, yl, fl = _torch_ptyphi(lv)
        pr, yr, fr = _torch_ptyphi(rv)
        z = torch.minimum(pl, pr) / (pl + pr).clamp(min=1e-300)
        thr = zcut * (_dr2(yl, fl, yr, fr).sqrt() / R0) ** beta if beta else zcut
        done |= z > thr
        node = torch.where(done, node, torch.where(pl >= pr, left, right))
    v = nodes[ar, node]
    return (v[:, 3] ** 2 - (v[:, :3] ** 2).sum(1)).clamp(min=0).sqrt()


def substructure(p4, mask, device="cpu", chunk=4096, zcut=0.1, sd_beta=0.0, R0=0.8, nsub_beta=1.0, nmax=3):
    """Soft-drop mass and N-subjettiness computed from the constituents, (N,) numpy arrays.

    sdmass: Cambridge/Aachen reclustering, soft drop with z_cut = 0.1, beta = 0, R0 = 0.8
    (mMDT). tau1..tau{nmax}: beta = 1, R0 = 0.8, axes from exclusive kT clustering to N
    subjets (E-scheme), tau_N = sum_i pt_i min_k dR_ik / (R0 sum_i pt_i); 0 when a jet has
    at most N particles. Angles use rapidity. Batched in torch so it runs on the GPU; the
    same code is used for unperturbed and perturbed jets (WP3d), so the file's
    jet_sdmass / jet_tauN (computed by JetClass with all particles) are not mixed in.
    """
    import torch

    out = {k: [] for k in ["sdmass"] + [f"tau{n}" for n in range(1, nmax + 1)]}
    P = mask.shape[1]
    for s in range(0, len(mask), chunk):
        m = torch.from_numpy(np.asarray(mask[s:s + chunk]) > 0).to(device)
        p = int(m.sum(1).max()) if m.numel() else 0
        p = max(p, 2)
        m = m[:, :p]
        v = torch.from_numpy(np.ascontiguousarray(np.transpose(p4[s:s + chunk, :, :p], (0, 2, 1)))).to(device,
                                                                                                      torch.float64)
        v = v * m[..., None]
        nodes, children, root, _ = _cluster(v, m, "ca")
        out["sdmass"].append(_soft_drop_mass(nodes, children, root, zcut, sd_beta, R0).cpu().numpy())
        del nodes, children
        _, _, _, snaps = _cluster(v, m, "kt", snapshots=range(1, nmax + 1))
        pt, y, phi = _torch_ptyphi(v)
        pt = torch.where(m, pt, 0)
        norm = (pt.sum(1) * R0).clamp(min=1e-300)
        for n in range(1, nmax + 1):
            av, am = snaps[n]
            _, ay, aphi = _torch_ptyphi(av)
            d = _dr2(y[:, :, None], phi[:, :, None], ay[:, None, :], aphi[:, None, :]).sqrt()
            d = torch.where(am[:, None, :], d, torch.inf).min(2).values
            d = torch.where(m, d, 0) ** nsub_beta
            tau = (pt * d).sum(1) / norm
            out[f"tau{n}"].append(torch.where(m.sum(1) > n, tau, 0).cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def basic(p4, mask, jet=None, extra=None):
    """Named scalar observables, each an (N,) array."""
    m = mask > 0
    pt, y, phi = _ptyphi(p4, mask)
    pt = np.where(m, pt, 0.0)
    tot = p4 * mask[:, None, :]
    j = tot.sum(-1)
    jpt = np.hypot(j[:, 0], j[:, 1])
    jy = 0.5 * np.log((j[:, 3] + j[:, 2]) / (j[:, 3] - j[:, 2]))
    jphi = np.arctan2(j[:, 1], j[:, 0])
    dphi = (np.where(m, phi, 0) - jphi[:, None] + np.pi) % (2 * np.pi) - np.pi
    dr = np.hypot(np.where(m, y, 0) - jy[:, None], dphi)
    out = {
        "mass": np.sqrt(np.clip(j[:, 3] ** 2 - (j[:, :3] ** 2).sum(-1), 0, None)),
        "width": (pt * dr).sum(-1) / jpt,
        "ptd": np.sqrt((pt ** 2).sum(-1)) / pt.sum(-1),
        "n_constituents": m.sum(-1).astype(float),
    }
    if jet is not None:
        for k in ("sdmass", "tau1", "tau2", "tau3", "tau4"):
            if k in jet:
                out[k] = jet[k]
        if "tau1" in jet:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["tau21"] = np.nan_to_num(jet["tau2"] / jet["tau1"])
                out["tau32"] = np.nan_to_num(jet["tau3"] / jet["tau2"])
    if extra is not None:
        charged = m & (extra["part_charge"] != 0)
        out["n_charged"] = charged.sum(-1).astype(float)
        for k in ("part_isPhoton", "part_isNeutralHadron", "part_isElectron", "part_isMuon"):
            out["n_" + k[7:].lower()] = (m & (extra[k] > 0)).sum(-1).astype(float)
        out["max_abs_d0"] = np.where(m, np.abs(np.tanh(extra["part_d0val"])), 0).max(-1)
    return out
