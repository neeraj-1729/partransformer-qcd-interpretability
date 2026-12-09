#!/usr/bin/env python3
"""WP4 P1a-c and P2 (WP4_CONTROLS.md): controls for the IRC readouts.

1a  Energy Flow Network (EFN) and Particle Flow Network (PFN), Komiske et al. 2018: Phi is an
    MLP 2 -> 100 -> 100 -> 128 (ReLU after every layer) on (d_eta, d_phi) relative to the
    constituent-sum jet axis; latent O = sum_i z_i Phi_i with z_i = pT_i / sum pT; F is an MLP
    128 -> 100 -> 100 -> 10. PFN: Phi on (z_i, d_eta_i, d_phi_i), unweighted sum. Trained on the
    200k fit jets (Adam lr 1e-3, batch 512, up to 20 epochs, early stopping on a fixed 10% of
    the fit jets). Ridge readouts (irc_response.fit_probes, same targets and alpha grid) are fitted
    on O of the fit jets.
1b  LEACE erasers (jetsae.erasure, as in concept_erasure.py: 20 equal-population bins, one-hot,
    svd tol 0.01) of n_constituents, and of n_constituents and ptd jointly, fitted on the
    ParT_kin cls_blocks.1 activations of the fit jets (constituent-sum axis, as the WP3d probes);
    the readouts are refitted on the erased activations.
1c  999 random unit directions at cls_blocks.1 drawn from the fit-jet activation covariance
    (v ~ Sigma^{1/2} g) and 999 isotropic ones; R = <|v.dx|> / sd(v.x) on five sets.
P2  Per-particle collinear test (scripts/irc_tokens.py definitions) of the 128 per-particle terms
    of the EFN (z_i Phi_i) and the PFN (Phi_i) under the exact keep-mode split of the hardest
    constituent.

Every WP3d jet set (irc_response.jet_sets, same seeds) is run. For the EFN, the PFN and the two
erased-readout variants a run directory in the format of irc_response.py is written
(raw/<set>.npz, response_meta.json), so scripts/irc_rules.py applies the WP3d rules unchanged.

Example:
    python3 scripts/wp4_irc_controls.py data/jetclass/*.root --device cuda -o runs/wp4
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import irc_response as ir  # noqa: E402
import irc_tokens as it  # noqa: E402
from jetsae import erasure, inputs, irc  # noqa: E402

DIR_SETS = ["col_keep_a0", "col_scale_a0", "col_keep_a0.01", "soft_m0_f1e-05", "soft_m0_f0.0001"]
NBINS, SVD_TOL = 20, 0.01
RUNS = ["efn", "pfn", "erase_nconst", "erase_nconst_ptd"]


class FlowNet(nn.Module):
    def __init__(self, kind, latent=128):
        super().__init__()
        self.kind = kind
        n_in = 2 if kind == "efn" else 3
        self.phi = nn.Sequential(nn.Linear(n_in, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(),
                                 nn.Linear(100, latent), nn.ReLU())
        self.F = nn.Sequential(nn.Linear(latent, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, 10))

    def terms(self, x, m):
        """Per-particle terms (b, P, latent); x (b, P, 3) = (z, d_eta, d_phi), m (b, P)."""
        if self.kind == "efn":
            return x[..., :1] * self.phi(x[..., 1:]) * m[..., None]
        return self.phi(x) * m[..., None]

    def forward(self, x, m):
        O = self.terms(x, m).sum(1)
        return self.F(O), O


def flow_inputs(p4, mask):
    """(N, P, 3) float32 (z, d_eta, d_phi) about the constituent-sum axis; zero on padded slots."""
    raw = inputs.raw_particle_vars(p4, mask, inputs.jet_axis(p4, mask))
    pt = np.hypot(p4[:, 0], p4[:, 1]) * mask
    z = pt / pt.sum(1, keepdims=True)
    x = np.stack([z, raw["part_deta"], raw["part_dphi"]], -1)
    return np.nan_to_num(x * mask[..., None]).astype(np.float32)


@torch.no_grad()
def flow_apply(net, p4, mask, dev, bs=4096):
    x, m = flow_inputs(p4, mask), mask.astype(np.float32)
    lo, O = [], []
    for s in range(0, len(x), bs):
        a, b = net(torch.from_numpy(x[s:s + bs]).to(dev), torch.from_numpy(m[s:s + bs]).to(dev))
        lo.append(a.double().cpu().numpy())
        O.append(b.double().cpu().numpy())
    return np.concatenate(lo), np.concatenate(O)


def train_flow(kind, p4, mask, label, args):
    dev = args.device
    torch.manual_seed(args.seed)
    x = torch.from_numpy(flow_inputs(p4, mask)).to(dev)
    m = torch.from_numpy(mask.astype(np.float32)).to(dev)
    y = torch.from_numpy(label.astype(np.int64)).to(dev)
    perm = np.random.default_rng(args.seed).permutation(len(y))
    n_val = len(y) // 10
    va, tr = torch.from_numpy(perm[:n_val]).to(dev), torch.from_numpy(perm[n_val:]).to(dev)
    net = FlowNet(kind).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(args.epochs):
        net.train()
        order = tr[torch.randperm(len(tr), generator=g).to(dev)]
        tot = 0.0
        for s in range(0, len(order), args.flow_batch):
            idx = order[s:s + args.flow_batch]
            out, _ = net(x[idx], m[idx])
            loss = lossf(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            vl, vc = 0.0, 0
            for s in range(0, len(va), 4096):
                idx = va[s:s + 4096]
                out, _ = net(x[idx], m[idx])
                vl += float(lossf(out, y[idx])) * len(idx)
                vc += int((out.argmax(1) == y[idx]).sum())
        vl /= len(va)
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(tr), val_loss=vl, val_acc=vc / len(va)))
        print(f"[{kind}] epoch {ep + 1} train {tot / len(tr):.4f} val {vl:.4f} acc {vc / len(va):.4f}", flush=True)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, dict(history=hist, best_epoch=int(np.argmin([h["val_loss"] for h in hist]) + 1),
                     epochs_run=len(hist), n_train=int(len(tr)), n_val=int(n_val))


class Erased:
    """A LEACE eraser and readouts refitted on the erased fit activations."""

    def __init__(self, name, X_fit, z, Y_fit, moments, whitener, dev):
        self.name = name
        self.eraser = erasure.leace(moments, z, SVD_TOL, whitener)
        self.probes = ir.fit_probes(self.eraser(X_fit), Y_fit, dev)

    def __call__(self, cls, dev):
        return ir.apply_probes(self.probes, self.eraser(cls), dev)


def directions(X_fit, n, seed):
    """(128, 2n): n covariance directions (v ~ Sigma^{1/2} g) and n isotropic ones, unit norm."""
    rng = np.random.default_rng(seed)
    S = np.cov(X_fit, rowvar=False)
    ev, U = np.linalg.eigh(S)
    root = (U * np.sqrt(np.clip(ev, 0, None))) @ U.T
    V = np.concatenate([root @ rng.standard_normal((S.shape[0], n)), rng.standard_normal((S.shape[0], n))], 1)
    return V / np.linalg.norm(V, axis=0)


class TermAccumulator:
    """Per-component sums of irc_tokens.Accumulator for dense per-particle terms."""

    def __init__(self, L, dev):
        self.s = {k: torch.zeros(L, dtype=torch.float64, device=dev) for k in it.SUMS}
        self.n_tok = 0

    @torch.no_grad()
    def add(self, clean, pert, real, parent, d2):
        b = len(clean)
        rows = torch.arange(b, device=clean.device)
        zp, zd1, zd2 = clean[rows, parent], pert[rows, parent], pert[rows, d2]
        spec = real.clone()
        spec[rows, parent] = False
        sdz = ((pert - clean).abs() * spec[..., None]).sum(1)
        sz = (clean * spec[..., None]).sum(1)
        J = ((zp > 0) | (zd1 > 0) | (zd2 > 0)).double()
        s = self.s
        s["n_parent"] += (zp > 0).double().sum(0)
        s["n_J"] += J.sum(0)
        s["sum_zp"] += (J * zp).sum(0)
        s["sum_add"] += (J * (zd1 + zd2 - zp).abs()).sum(0)
        s["sum_copy"] += (J * 0.5 * ((zd1 - zp).abs() + (zd2 - zp).abs())).sum(0)
        s["sum_spec_dz"] += (J * sdz).sum(0)
        s["sum_spec_z"] += (J * sz).sum(0)
        s["n_fire_tok"] += ((clean > 0) & real[..., None]).double().sum((0, 1))
        self.n_tok += int(real.sum())

    def numpy(self):
        return {k: v.cpu().numpy() for k, v in self.s.items()} | {"n_tok": self.n_tok}


@torch.no_grad()
def additivity(nets, ev, dev, bs=2048):
    p4, mask = ev["p4"], ev["mask"]
    p4s, ms, ok, parent, d2 = it.split_jets(p4, mask)
    assert ok.all()
    xc, xs = flow_inputs(p4, mask), flow_inputs(p4s, ms)
    acc = {k: TermAccumulator(128, dev) for k in nets}
    for s in range(0, len(p4), bs):
        sl = slice(s, s + bs)
        mc = torch.from_numpy(mask[sl].astype(np.float32)).to(dev)
        mp = torch.from_numpy(ms[sl].astype(np.float32)).to(dev)
        par = torch.from_numpy(parent[sl]).to(dev)
        dd = torch.from_numpy(d2[sl]).to(dev)
        for k, net in nets.items():
            tc = net.terms(torch.from_numpy(xc[sl]).to(dev), mc).double()
            tp = net.terms(torch.from_numpy(xs[sl]).to(dev), mp).double()
            acc[k].add(tc, tp, mc > 0, par, dd)
    rows, raw = [], {}
    for k, a in acc.items():
        s = a.numpy()
        A, C, S = it.ratios(s)
        cls = it.classify(A, C, S, s["n_parent"])
        raw[k] = dict(A=A, C=C, S=S, n_parent=s["n_parent"], cls=cls)
        c = cls[cls != "unclassified"]
        rows.append(dict(network=k, n_components=len(cls), n_classified=int(len(c)),
                         additive=int((c == "additive").sum()), copying=int((c == "copying").sum()),
                         neither=int((c == "neither").sum()), unclassified=int((cls == "unclassified").sum()),
                         A_max_classified=float(A[cls != "unclassified"].max()) if len(c) else None,
                         A_median_classified=float(np.median(A[cls != "unclassified"])) if len(c) else None,
                         C_median_classified=float(np.median(C[cls != "unclassified"])) if len(c) else None,
                         S_max_classified=float(S[cls != "unclassified"].max()) if len(c) else None,
                         n_jets=int(len(p4))))
    return rows, raw


def write_meta(run, args, n_eval, n_excl, ref_names, probe_names, probes, eval_r2, extra=None):
    meta = dict(n_eval=n_eval, n_excluded_full=n_excl, sets=[s for s, *_ in ir.jet_sets()], eligible={},
                ref_names=ref_names, probe_names=probe_names, probe_cv_r2=probes["cv_r2"].tolist(),
                probe_alpha=probes["alpha"].tolist(), probe_eval_r2=eval_r2,
                args=dict(n_boot=args.n_boot, boot_seed=args.boot_seed), **(extra or {}))
    (run / "response_meta.json").write_text(json.dumps(meta, indent=1))


_WP3D = {}


def wp3d_refs(run, name, ref_names, ev):
    """Reference observables of one WP3d set: unperturbed ref + d_ref (float32 differences, as stored)."""
    if "base" not in _WP3D:
        b = np.load(run / "raw" / "unperturbed.npz")
        assert list(b["ref_names"]) == list(ref_names), "reference names differ from WP3d"
        assert np.array_equal(b["src"], ev["src"]) and np.array_equal(b["label"], ev["label"]), "jets differ from WP3d"
        _WP3D["base"] = b["ref"].astype(np.float64)
    if name == "unperturbed":
        return _WP3D["base"]
    return _WP3D["base"] + np.load(run / "raw" / f"{name}.npz")["d_ref"].astype(np.float64)


def part_fit(X_fit, ref_fit, ref_names, Y_fit, args):
    """ParT_kin readouts, the two erasers (refitted readouts) and the random directions."""
    dev = args.device
    probes = ir.fit_probes(X_fit, Y_fit, dev)
    moments = erasure.Moments(X_fit.shape[1])
    moments.add_rows(X_fit)
    wh = erasure.Whitener(moments.cov_xx())
    col = {n: ref_fit[:, ref_names.index(n)] for n in ("n_constituents", "ptd")}
    edges = {n: erasure.quantile_edges(v, NBINS) for n, v in col.items()}
    oh = {n: erasure.one_hot_bins(v, edges[n]) for n, v in col.items()}
    erased = {"erase_nconst": Erased("erase_nconst", X_fit, oh["n_constituents"], Y_fit, moments, wh, dev),
              "erase_nconst_ptd": Erased("erase_nconst_ptd", X_fit,
                                         np.column_stack([oh["n_constituents"], oh["ptd"]]), Y_fit, moments, wh, dev)}
    return probes, erased, directions(X_fit, args.n_dir, args.dir_seed), wh


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--fit-first", type=int, default=20000)
    ap.add_argument("--fit-jets", type=int, default=4000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--n-dir", type=int, default=999)
    ap.add_argument("--dir-seed", type=int, default=20261209)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--flow-batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--part", choices=["yes", "no", "only"], default="yes",
                    help="no: EFN/PFN and P2 only (no ParT_kin); only: ParT_kin parts (1b, 1c) only")
    ap.add_argument("--refs-from", default=None,
                    help="read the evaluation-set reference observables from this WP3d run (raw/*.npz) instead of "
                         "recomputing them (same jets, perturbations and seeds); the jet lists must match exactly")
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    use_part, use_flow = args.part != "no", args.part != "only"
    args.variant, args.efp_backend, args.n_jobs = "kin", "torch", None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev, t0 = args.device, time.time()
    out = Path(args.outdir)
    files = sorted(args.files)
    runs = {r: out / "efn_pfn" / r if r in ("efn", "pfn") else out / "readout_erasure" / r for r in RUNS
            if (r in ("efn", "pfn") and use_flow) or (r not in ("efn", "pfn") and use_part)}
    for r in runs.values():
        (r / "raw").mkdir(parents=True, exist_ok=True)
    (out / "efn_pfn").mkdir(parents=True, exist_ok=True)

    # --- fit jets: ParT_kin cls_blocks.1, references, probes, erasers; EFN / PFN training ---
    fit = ir.read_block(files, args.fit_first, args.fit_jets, drop_full=False)
    ref_fit, ref_names = ir.references(fit["p4"], fit["mask"], args)
    probe_names = ir.PROBE_SCALARS + [n for n in ref_names if n.startswith("efp")]
    Y_fit = ref_fit[:, [ref_names.index(n) for n in probe_names]]
    n_fit = len(Y_fit)
    nets, training, flow_probes, erased = {}, {}, {}, {}
    if use_part:
        fwd = ir.Forward({}, args)
        X_fit = ir.run_cls(fwd, fit["p4"], fit["mask"], args).astype(np.float64)
        probes, erased, V, wh = part_fit(X_fit, ref_fit, ref_names, Y_fit, args)
        del X_fit
        print(f"fit jets {n_fit}: probes and erasers done ({time.time() - t0:.0f} s); erased ranks "
              + ", ".join(f"{k} {e.eraser.rank}" for k, e in erased.items()), flush=True)
    for kind in ("efn", "pfn") if use_flow else ():
        t = time.time()
        nets[kind], training[kind] = train_flow(kind, fit["p4"], fit["mask"], fit["label"], args)
        _, O_fit = flow_apply(nets[kind], fit["p4"], fit["mask"], dev)
        flow_probes[kind] = ir.fit_probes(O_fit, Y_fit, dev)
        training[kind]["train_s"] = time.time() - t
        torch.save(nets[kind].state_dict(), out / "efn_pfn" / f"{kind}.pt")
    del fit, ref_fit

    # --- evaluation jets ---
    ev = ir.read_block(files, args.eval_first, args.eval_jets, drop_full=True)
    N, n_excl = len(ev["label"]), sum(ev["n_full"])
    print(f"{N} evaluation jets ({n_excl} excluded at 128 particles)", flush=True)
    counts = irc.bootstrap_counts(N, args.n_boot, args.boot_seed).astype(np.float64)
    base, dirs, readR = {}, {}, {}
    for name, kind, kw, stream in [("unperturbed", None, {}, 0)] + ir.jet_sets():
        ts = time.time()
        p4, mask, _ = (ev["p4"], ev["mask"], None) if kind is None else \
            ir.perturb(ev["p4"], ev["mask"], kind, kw, stream)
        if args.refs_from:
            ref = wp3d_refs(Path(args.refs_from), name, ref_names, ev)
        else:
            ref, _ = ir.references(p4, mask, args)
        y, q, cls, logits = {}, {}, None, None  # y: run -> (logits, probe)
        if use_part:
            logits, cls, _, _ = fwd(p4, mask)
            cls = cls.astype(np.float64)
            q = {"probe": ir.apply_probes(probes, cls, dev)}
            q.update({k: e(cls, dev) for k, e in erased.items()})
        for kind_ in nets:
            lo, O = flow_apply(nets[kind_], p4, mask, dev)
            y[kind_] = (lo, ir.apply_probes(flow_probes[kind_], O, dev))
        for k in erased:
            y[k] = (logits.astype(np.float64), q[k])
        if kind is None:
            base = dict(ref=ref, cls=cls, q=q, y=y, logits=None if logits is None else logits.astype(np.float64))
            for r, (lo, pr) in y.items():
                np.savez(runs[r] / "raw" / "unperturbed.npz", ref=ref, ref_names=ref_names, logits=lo, probe=pr,
                         probe_names=probe_names, label=ev["label"], src=ev["src"])
            sd_dir = (cls @ V).std(0) if use_part else None
        else:
            for r, (lo, pr) in y.items():
                np.savez(runs[r] / "raw" / f"{name}.npz", d_ref=(ref - base["ref"]).astype(np.float32),
                         d_logits=(lo - base["y"][r][0]).astype(np.float32),
                         d_probe=(pr - base["y"][r][1]).astype(np.float32), pred=lo.argmax(1).astype(np.int8))
            if name in DIR_SETS and use_part:
                dx = cls - base["cls"]
                dirs[name] = np.abs(dx @ V).mean(0) / np.maximum(sd_dir, 1e-300)
                readR[name] = {k: np.abs(v - base["q"][k]).mean(0) / np.maximum(base["q"][k].std(0), 1e-300)
                               for k, v in q.items()}
        print(f"{name:22s} {time.time() - ts:6.1f} s" + ("" if kind is None else
              "  R(mass readout) " + " ".join(f"{r} {np.abs(y[r][1][:, 0] - base['y'][r][1][:, 0]).mean() / base['y'][r][1][:, 0].std():.3g}"
                                                for r in y)), flush=True)

    # --- 1a training summary, run metadata, readout R^2 before / after erasure ---
    tr = dict(n_fit=n_fit, n_eval=N, args=vars(args))
    for kind in nets:
        lo, pr = base["y"][kind]
        tr[kind] = dict(training[kind], eval_accuracy=float((lo.argmax(1) == ev["label"]).mean()),
                        readout_cv_r2=dict(zip(probe_names[:7], flow_probes[kind]["cv_r2"][:7].tolist())),
                        readout_eval_r2=dict(zip(probe_names[:7], ir.eval_r2(pr, base["ref"], ref_names, probe_names)[:7])),
                        readout_eval_r2_efp_median=float(np.median(ir.eval_r2(pr, base["ref"], ref_names, probe_names)[7:])))
        write_meta(runs[kind], args, N, n_excl, ref_names, probe_names, flow_probes[kind],
                   ir.eval_r2(pr, base["ref"], ref_names, probe_names), dict(network=kind))
    if use_flow:
        (out / "efn_pfn" / "training.json").write_text(json.dumps(tr, indent=1))
    if use_part:
        part_outputs(out, args, base, erased, wh, dirs, readR, probe_names, ref_names, runs, N, n_excl, ev)
    if use_flow:
        p2_outputs(out, nets, ev, dev)
    print(f"done in {time.time() - t0:.0f} s")


def part_outputs(out, args, base, erased, wh, dirs, readR, probe_names, ref_names, runs, N, n_excl, ev):
    (out / "readout_erasure" / "accuracy.json").write_text(json.dumps(
        dict(part_kin_eval_accuracy=float((base["logits"].argmax(1) == ev["label"]).mean()), n_eval=N)))
    r2 = {"original": ir.eval_r2(base["q"]["probe"], base["ref"], ref_names, probe_names)}
    for k, e in erased.items():
        r2[k] = ir.eval_r2(base["q"][k], base["ref"], ref_names, probe_names)
        write_meta(runs[k], args, N, n_excl, ref_names, probe_names, e.probes, r2[k],
                   dict(erased_rank=int(e.eraser.rank), erased_concepts=k))
    rows = [dict(readout=n, **{f"eval_r2_{k}": float(v[i]) for k, v in r2.items()}) for i, n in enumerate(probe_names[:7])]
    rows.append(dict(readout="efp_median", **{f"eval_r2_{k}": float(np.median(v[7:])) for k, v in r2.items()}))
    write_csv(out / "readout_erasure" / "r2.csv", rows)
    (out / "readout_erasure" / "ranks.json").write_text(json.dumps(
        {k: int(e.eraser.rank) for k, e in erased.items()} | {"whitened_rank": int(wh.rank)}, indent=1))

    # --- 1c random-direction null ---
    rows = []
    for s in DIR_SETS:
        nc, iso = dirs[s][:args.n_dir], dirs[s][args.n_dir:]
        for k, Rk in readR[s].items():
            for n in probe_names[:7] + ["efp_mean"]:
                R = float(Rk[7:].mean()) if n == "efp_mean" else float(Rk[probe_names.index(n)])
                rows.append(dict(set=s, readouts=k, readout=n, R=R,
                                 pct_cov=float(100 * (nc <= R).mean()), cov_median=float(np.median(nc)),
                                 cov_q95=float(np.quantile(nc, 0.95)),
                                 pct_iso=float(100 * (iso <= R).mean()), iso_median=float(np.median(iso)),
                                 iso_q95=float(np.quantile(iso, 0.95)),
                                 at_or_below_cov_median=bool(R <= np.median(nc))))
    write_csv(out / "random_directions.csv", rows)
    np.savez(out / "random_directions_null.npz", sets=DIR_SETS, R_cov=np.stack([dirs[s][:args.n_dir] for s in DIR_SETS]),
             R_iso=np.stack([dirs[s][args.n_dir:] for s in DIR_SETS]))



def p2_outputs(out, nets, ev, dev):
    rows, raw = additivity(nets, ev, dev)
    write_csv(out / "additivity_controls.csv", rows)
    np.savez(out / "additivity_controls_raw.npz", **{f"{k}_{a}": v[a] for k, v in raw.items() for a in v})
    for r in rows:
        print(f"P2 {r['network']}: additive {r['additive']}, copying {r['copying']}, neither {r['neither']} "
              f"of {r['n_classified']} classified (A max {r['A_max_classified']}, S max {r['S_max_classified']})",
              flush=True)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
