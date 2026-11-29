#!/usr/bin/env python3
"""IRC response of ParT_kin, its linear readouts and its SAE latents (WP3d, PLAN.md section 5).

Every evaluation jet is perturbed once per jet set (fixed seeds): exact and near-collinear
splits of the hardest constituent (z = 0.5, daughters keep the parent's mass or split it),
exploratory splits of a random constituent and at z = 0.1, one soft particle at energy
fractions 1e-5 ... 1e-2 (massless or a charged pion), and a random permutation of the
constituents (noise floor). Inputs are rebuilt from the perturbed 4-vectors with
jetsae.inputs, using the jet axis from the constituents for every set, the unperturbed one
included. Recorded per set:
  - the ten ParT_kin logits and the predicted class;
  - ridge probes at cls_blocks.1, fitted on the fit jets, for mass, sdmass, width, tau21,
    tau32, n_constituents, ptd and the 101 log EFPs (d <= 5);
  - reference observables from jetsae.observables (mass, sdmass, width, tau2, tau3, tau21,
    tau32, n_constituents, ptd, log EFPs);
  - per-jet summed activation at blocks.7 of every latent of the seed-0 SAEs of each config:
    kin (eligible: runs/criteria), kin_shuffled on the real activations, and kin_random on
    random-init ParT_kin (seed 0); control eligibility is token frequency >= 1e-4 on the
    unperturbed evaluation jets.
Small quantities are written per set as differences from the unperturbed jets
(raw/<set>.npz). Latents are reduced on the GPU: per set the response R = mean |dy| / sd(y),
and for the sets the rules need, its 1,000 bootstrap draws with the resample counts of
jetsae.irc.bootstrap_counts (raw/latents_*.npz). scripts/irc_rules.py applies the rules.

With --variant full (WP3h), ParT_full is run instead, without SAEs (--configs with no value):
collinear daughters inherit the parent's charge, PID flags and track parameters, and the soft
particle is a photon with zero charge and track parameters (irc.SOFT_EXTRA).

Example:
    python3 scripts/irc_response.py data/jetclass/*.root --device cuda --n-jobs 16 -o runs/irc
    python3 scripts/irc_response.py data/jetclass/*.root --variant full --configs --device cuda -o runs/part_full/irc
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs, irc, observables  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import ActivationRecorder, load_part  # noqa: E402
from jetsae.sae import TopKSAE  # noqa: E402

HOOK, CLS = "blocks.7", "cls_blocks.1"
MIN_FREQ = 1e-4
ALPHAS = (1e-2, 1e-1, 1, 10, 100, 1000)
PROBE_SCALARS = ["mass", "sdmass", "width", "tau21", "tau32", "n_constituents", "ptd"]
REF_SCALARS = ["mass", "sdmass", "width", "tau2", "tau3", "tau21", "tau32", "n_constituents", "ptd"]
SEED = 20261123


def jet_sets():
    """(name, kind, kwargs, rng stream). Soft sets share one stream, so each jet gets the same
    direction at every fraction and mass; the random-constituent splits share another."""
    sets = [("permutation", "perm", {}, 1)]
    for mass in ("keep", "scale"):
        for a in (0.0, 1e-3, 1e-2, 1e-1):
            sets.append((f"col_{mass}_a{a:g}", "col", dict(z=0.5, which="hardest", angle=a, mass=mass), 2))
        sets.append((f"col_{mass}_random_a0", "col", dict(z=0.5, which="random", angle=0.0, mass=mass), 3))
        sets.append((f"col_{mass}_z0.1_a0", "col", dict(z=0.1, which="hardest", angle=0.0, mass=mass), 2))
    for name, m in (("m0", 0.0), ("mpi", irc.PION_MASS)):
        for f in (1e-5, 1e-4, 1e-3, 1e-2):
            sets.append((f"soft_{name}_f{f:g}", "soft", dict(energy_fraction=f, mass=m), 4))
    return sets


# Sets whose latent bootstrap draws are kept (test points, slope points, exploratory exact splits).
DRAW_SETS = [s for s, *_ in jet_sets() if s.endswith("_a0") or any(s.endswith(f"_f{f:g}") for f in (1e-5, 1e-4, 1e-3))]


def perturb(p4, mask, kind, kw, stream, extra=None):
    """Perturbed (p4, mask, extra); extra is None for ParT_kin."""
    rng = np.random.default_rng([SEED, stream])
    fn = {"perm": irc.permute_constituents, "col": irc.collinear_split, "soft": irc.soft_emission}[kind]
    out = fn(p4, mask, rng=rng, extra=extra, **kw)
    return out[0], out[1], (out[3] if extra is not None else None)


def references(p4, mask, args):
    """Reference observables (N, n_ref) float64 and their names."""
    obs = observables.basic(p4, mask)
    sub = observables.substructure(p4, mask, device=args.device)
    with np.errstate(divide="ignore", invalid="ignore"):
        sub["tau21"] = np.nan_to_num(sub["tau2"] / sub["tau1"])
        sub["tau32"] = np.nan_to_num(sub["tau3"] / sub["tau2"])
    obs.update(sub)
    if args.efp_backend == "torch":
        efp, _ = observables.efps_torch(p4, mask, dmax=5, device=args.device)
    else:
        efp, _ = observables.efps(p4, mask, dmax=5, n_jobs=args.n_jobs)
    log_efp = np.log(np.clip(efp, 1e-12, None))
    names = REF_SCALARS + [f"efp{i}" for i in range(log_efp.shape[1])]
    return np.column_stack([obs[k] for k in REF_SCALARS] + [log_efp]), names


def load_sae(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"])
    sae.load_state_dict(ck["state_dict"])
    sae.norm_mean = torch.from_numpy(np.asarray(ck["norm_mean"], dtype=np.float32)).to(device)
    sae.norm_scale = float(ck["norm_scale"])
    return sae.to(device).eval()


class Forward:
    """ParT (--variant) and random-init ParT_kin on one jet set: logits, cls_blocks.1 and per-jet latent sums."""

    def __init__(self, saes, args):
        root = Path(__file__).resolve().parent.parent
        self.models = {"main": load_part(args.variant, root / "models", args.device)}
        if any(v == "kin_random" for v, _ in saes):
            self.models["kin_random"] = load_part("kin", root / "models", args.device, random_init_seed=0)
        self.saes, self.args = saes, args  # saes: {(variant, config): sae}; variant -> model: kin / kin_random

    @torch.no_grad()
    def __call__(self, p4, mask, extra=None):
        a, dev = self.args, self.args.device
        N = len(mask)
        sums = {key: torch.zeros(N, sae.enc.out_features, device=dev) for key, sae in self.saes.items()}
        fired = {key: torch.zeros(sae.enc.out_features, device=dev, dtype=torch.float64) for key, sae in self.saes.items()}
        logits, cls = [], []
        n_tok = 0
        for s in range(0, N, a.batch_size):
            e = min(s + a.batch_size, N)
            ex = None if extra is None else {k: a_[s:e] for k, a_ in extra.items()}
            f, v, m = inputs.build_inputs(p4[s:e], mask[s:e], a.variant, extra=ex)
            p = int(m[:, 0].sum(1).max())
            x, vv, mm = (torch.from_numpy(t[..., :p]).to(dev) for t in (f, v, m))
            real = mm[:, 0] > 0  # (b, P)
            jet_of = torch.arange(s, e, device=dev)[:, None].expand(-1, p)[real]
            n_tok += int(real.sum())
            for mname, model in self.models.items():
                rec_names = [HOOK, CLS] if mname == "main" else [HOOK]
                with ActivationRecorder(model, rec_names) as rec:
                    out = model(x, v=vv, mask=mm)
                tokens = rec.acts[HOOK].transpose(0, 1)[real].float()  # (T, C)
                if mname == "main":
                    logits.append(out.float().cpu().numpy())
                    cls.append(rec.acts[CLS][0].float().cpu().numpy())
                for (variant, config), sae in self.saes.items():
                    if (variant == "kin_random") != (mname == "kin_random"):
                        continue
                    xs = (tokens - sae.norm_mean) / sae.norm_scale
                    top = torch.relu(sae.enc(xs - sae.b_dec)).topk(sae.k, dim=-1)
                    L = sae.enc.out_features
                    flat = (jet_of[:, None] * L + top.indices).reshape(-1)
                    sums[(variant, config)].view(-1).index_add_(0, flat, top.values.reshape(-1))
                    pos = top.values.reshape(-1) > 0
                    fired[(variant, config)].index_add_(0, top.indices.reshape(-1)[pos],
                                                        torch.ones(int(pos.sum()), device=dev, dtype=torch.float64))
        freq = {key: (fr / n_tok).cpu().numpy() for key, fr in fired.items()}
        return np.concatenate(logits), np.concatenate(cls), sums, freq


def fit_probes(X, Y, device, folds=5, seed=0):
    """Ridge probes Y ~ X on standardised X and Y, alpha per target by k-fold CV over ALPHAS.

    Returns (mx, sx, W, b, my, sy, alpha, cv_r2): prediction = ((X - mx) / sx) @ W + b, in Y units."""
    X = torch.from_numpy(X).to(device).double()
    Y = torch.from_numpy(Y).to(device).double()
    mx, sx = X.mean(0), X.std(0).clamp(min=1e-12)
    my, sy = Y.mean(0), Y.std(0).clamp(min=1e-12)
    Xs, Ys = (X - mx) / sx, (Y - my) / sy
    fold = torch.from_numpy(np.random.default_rng(seed).permutation(len(X)) % folds).to(device)
    r2 = torch.zeros(len(ALPHAS), Y.shape[1], dtype=torch.float64, device=device)
    for f in range(folds):
        tr, te = fold != f, fold == f
        A = Xs[tr].T @ Xs[tr]
        B = Xs[tr].T @ (Ys[tr] - Ys[tr].mean(0))
        sst = ((Ys[te] - Ys[te].mean(0)) ** 2).sum(0)
        for i, alpha in enumerate(ALPHAS):
            W = torch.linalg.solve(A + alpha * torch.eye(len(A), device=device, dtype=A.dtype), B)
            pred = Xs[te] @ W + Ys[tr].mean(0)
            r2[i] += (1 - ((Ys[te] - pred) ** 2).sum(0) / sst.clamp(min=1e-300)) / folds
    best = r2.argmax(0)
    A = Xs.T @ Xs
    B = Xs.T @ Ys
    W = torch.stack([torch.linalg.solve(A + ALPHAS[int(best[t])] * torch.eye(len(A), device=device, dtype=A.dtype),
                                        B[:, t]) for t in range(Y.shape[1])], 1)
    W = W * sy  # back to Y units; intercept: my (Xs, Ys centred)
    return dict(mx=mx, sx=sx, W=W, b=my, alpha=np.array([ALPHAS[int(i)] for i in best.cpu()]),
                cv_r2=r2.max(0).values.cpu().numpy())


def apply_probes(pr, X, device):
    X = torch.from_numpy(X).to(device).double()
    return (((X - pr["mx"]) / pr["sx"]) @ pr["W"] + pr["b"]).cpu().numpy()


def read_block(files, first, n, drop_full, variant="kin"):
    p4, mask, label, n_full, src, extra = [], [], [], [], [], []
    for fi, f in enumerate(files):
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=variant != "kin")
        full = d["mask"].sum(1) >= d["mask"].shape[1]
        keep = ~full if drop_full else np.ones(len(full), dtype=bool)
        n_full.append(int(full.sum()))
        p4.append(d["p4"][keep])
        mask.append(d["mask"][keep])
        label.append(d["label"][keep])
        if variant != "kin":
            extra.append({k: v[keep] for k, v in d["extra"].items()})
        src.append(np.column_stack([np.full(keep.sum(), fi), first + np.flatnonzero(keep)]))
    return dict(p4=np.concatenate(p4), mask=np.concatenate(mask), label=np.concatenate(label), n_full=n_full,
                src=np.concatenate(src),
                extra={k: np.concatenate([e[k] for e in extra]) for k in extra[0]} if extra else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--variant", default="kin", choices=["kin", "full"])
    ap.add_argument("--configs", nargs="*", default=["1024:8", "4096:16", "4096:32"],
                    help="SAE configs (ParT_kin only; pass none for --variant full)")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--criteria", default="runs/criteria")
    ap.add_argument("--fit-first", type=int, default=20000)
    ap.add_argument("--fit-jets", type=int, default=4000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--efp-backend", choices=["torch", "energyflow"], default="torch",
                    help="torch: observables.efps_torch on --device; energyflow: observables.efps on the CPU")
    ap.add_argument("--n-jobs", type=int, default=None, help="processes for the energyflow backend")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = args.device
    t0 = time.time()
    timing = {}
    out = Path(args.outdir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    files = sorted(args.files)

    saes = {}
    for c in args.configs:
        L, k = map(int, c.split(":"))
        for v in ("kin", "kin_shuffled", "kin_random"):
            saes[(v, f"L{L}_k{k}")] = load_sae(Path(args.saes) / f"{v}_{HOOK}_L{L}_k{k}_s0.pt", dev)
    fwd = Forward(saes, args)

    # --- probes on the fit jets ---
    t = time.time()
    if args.variant != "kin" and args.configs:
        sys.exit("SAEs exist only for ParT_kin: pass --configs with no value for --variant full")
    fit = read_block(files, args.fit_first, args.fit_jets, drop_full=False, variant=args.variant)
    X_fit = run_cls(fwd, fit["p4"], fit["mask"], args, fit["extra"])
    timing["fit_forward_s"] = time.time() - t
    t = time.time()
    ref_fit, ref_names = references(fit["p4"], fit["mask"], args)
    timing["fit_references_s"] = time.time() - t
    probe_names = PROBE_SCALARS + [n for n in ref_names if n.startswith("efp")]
    Y_fit = ref_fit[:, [ref_names.index(n) for n in probe_names]]
    probes = fit_probes(X_fit, Y_fit, dev)
    n_fit = len(X_fit)
    del fit, X_fit, ref_fit, Y_fit
    print(f"probes fitted on {n_fit} jets ({time.time() - t0:.0f} s); CV R^2: " +
          ", ".join(f"{n} {r:.3f}" for n, r in zip(probe_names[:7], probes["cv_r2"][:7])) +
          f", EFP median {np.median(probes['cv_r2'][7:]):.3f}", flush=True)

    # --- evaluation jets ---
    ev = read_block(files, args.eval_first, args.eval_jets, drop_full=True, variant=args.variant)
    N = len(ev["label"])
    print(f"{N} evaluation jets; excluded at the 128-particle limit: {sum(ev['n_full'])} "
          f"(of {N + sum(ev['n_full'])})", flush=True)
    counts = torch.from_numpy(irc.bootstrap_counts(N, args.n_boot, args.boot_seed)).to(dev)

    # Cross-checks on unperturbed jets: GPU EFPs vs energyflow; constituent-level substructure vs the file.
    t = time.time()
    sel = np.random.default_rng(0).choice(N, min(200, N), replace=False)
    a, _ = observables.efps(ev["p4"][sel], ev["mask"][sel], dmax=5, n_jobs=args.n_jobs)
    b, _ = observables.efps_torch(ev["p4"][sel], ev["mask"][sel], dmax=5, device=dev)
    checks = dict(efp_torch_vs_energyflow_max_rel=float(np.abs(b / a - 1).max()), n_check=len(sel))
    jf = {k: [] for k in ("sdmass", "tau1", "tau2", "tau3")}
    for f in files[:2]:  # the first two files' kept jets are the first rows of ev
        d = read_jetclass(f, max_jets=args.eval_jets, first_jet=args.eval_first, extra=False)
        for k in jf:
            jf[k].append(d["jet"][k][d["mask"].sum(1) < d["mask"].shape[1]])
    jf = {k: np.concatenate(v) for k, v in jf.items()}
    n2 = len(jf["sdmass"])
    sub = observables.substructure(ev["p4"][:n2], ev["mask"][:n2], device=dev)
    for k in jf:
        checks[f"{k}_vs_file_pearson"] = float(np.corrcoef(sub[k], jf[k])[0, 1])
        checks[f"{k}_vs_file_median_ratio"] = float(np.median(sub[k][jf[k] > 0] / jf[k][jf[k] > 0]))
    print(f"cross-checks ({time.time() - t:.0f} s): {checks}", flush=True)

    sets = [("unperturbed", None, {}, 0)] + jet_sets()
    base = {}
    lat = {}  # per SAE: eligible, sd, R per set, draws per draw-set
    for name, kind, kw, stream in sets:
        ts = time.time()
        p4, mask, extra = (ev["p4"], ev["mask"], ev["extra"]) if kind is None else \
            perturb(ev["p4"], ev["mask"], kind, kw, stream, ev["extra"])
        t = time.time()
        ref, _ = references(p4, mask, args)
        t_ref = time.time() - t
        t = time.time()
        logits, cls, sums, freq = fwd(p4, mask, extra)
        t_fwd = time.time() - t
        probe = apply_probes(probes, cls, dev)
        n_const = mask.sum(1)
        if kind is None:
            base = dict(ref=ref, logits=logits, probe=probe, sums=sums, n_const=n_const)
            np.savez(out / "raw" / "unperturbed.npz", ref=ref, ref_names=ref_names, logits=logits, probe=probe,
                     probe_names=probe_names, label=ev["label"], src=ev["src"], cls=cls.astype(np.float32))
            for key, s in sums.items():
                variant, config = key
                if variant == "kin":
                    L, k = config[1:].split("_k")
                    with open(Path(args.criteria) / f"{HOOK}_L{L}_k{k}.csv", newline="") as fh:
                        elig = np.sort([int(r["latent"]) for r in csv.DictReader(fh)])
                else:
                    elig = np.flatnonzero(freq[key] >= MIN_FREQ)
                sd = s.std(0, unbiased=False)
                lat[key] = dict(eligible=elig, freq=freq[key], sd=sd, R={}, draws={},
                                n_eval_freq=int((freq[key] >= MIN_FREQ).sum()))
                print(f"{variant} {config}: {len(elig)} eligible latents ({lat[key]['n_eval_freq']} with "
                      f"frequency >= {MIN_FREQ:g} on these jets)", flush=True)
        else:
            assert (np.abs(n_const - base["n_const"]) == (0 if kind == "perm" else 1)).all()
            np.savez(out / "raw" / f"{name}.npz", d_ref=(ref - base["ref"]).astype(np.float32),
                     d_logits=(logits.astype(np.float64) - base["logits"]).astype(np.float32),
                     d_probe=(probe - base["probe"]).astype(np.float32), pred=logits.argmax(1).astype(np.int8))
            for key, s in sums.items():
                L = lat[key]
                e = torch.from_numpy(L["eligible"]).to(dev)
                sd = L["sd"][e].clamp(min=1e-30)
                absd = (s[:, e] - base["sums"][key][:, e]).abs() / sd
                L["R"][name] = absd.mean(0).cpu().numpy()
                if name in DRAW_SETS:
                    L["draws"][name] = (counts @ absd / N).cpu().numpy()
            del sums
        timing.setdefault("sets", {})[name] = dict(references_s=t_ref, forward_s=t_fwd, total_s=time.time() - ts)
        print(f"{name:22s} refs {t_ref:6.1f} s  forward+SAEs {t_fwd:6.1f} s  total {time.time() - ts:6.1f} s"
              + ("" if kind is None else f"  mean |dlogit| {np.abs(logits - base['logits']).mean():.4g}  "
                 f"dn_const R {np.abs(n_const - base['n_const']).mean() / base['ref'][:, REF_SCALARS.index('n_constituents')].std():.4f}"),
              flush=True)

    set_names = [s for s, *_ in jet_sets()]
    for (variant, config), L in lat.items():
        np.savez(out / "raw" / f"latents_{variant}_{config}.npz", eligible=L["eligible"], freq=L["freq"],
                 sd=L["sd"].cpu().numpy()[L["eligible"]], sets=set_names,
                 R=np.stack([L["R"][s] for s in set_names]), draw_sets=DRAW_SETS,
                 draws=np.stack([L["draws"][s] for s in DRAW_SETS]).astype(np.float32))
    meta = dict(checks=checks, n_eval=N, n_excluded_full=sum(ev["n_full"]), n_excluded_per_file=ev["n_full"], n_fit=n_fit,
                files=[Path(f).name for f in files], sets=set_names, draw_sets=DRAW_SETS, ref_names=ref_names,
                probe_names=probe_names, probe_cv_r2=probes["cv_r2"].tolist(), probe_alpha=probes["alpha"].tolist(),
                probe_eval_r2=eval_r2(base["probe"], base["ref"], ref_names, probe_names),
                eligible={f"{v}_{c}": int(len(L["eligible"])) for (v, c), L in lat.items()},
                eligible_by_eval_freq={f"{v}_{c}": L["n_eval_freq"] for (v, c), L in lat.items()},
                seed=SEED, timing=timing, total_s=time.time() - t0, args=vars(args))
    (out / "response_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


def eval_r2(pred, ref, ref_names, probe_names):
    y = ref[:, [ref_names.index(n) for n in probe_names]]
    return (1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist()


@torch.no_grad()
def run_cls(fwd, p4, mask, args, extra=None):
    """cls_blocks.1 activations of the main model only (fit jets)."""
    model, dev, out = fwd.models["main"], args.device, []
    for s in range(0, len(mask), args.batch_size):
        ex = None if extra is None else {k: a[s:s + args.batch_size] for k, a in extra.items()}
        f, v, m = inputs.build_inputs(p4[s:s + args.batch_size], mask[s:s + args.batch_size], args.variant, extra=ex)
        p = int(m[:, 0].sum(1).max())
        with ActivationRecorder(model, [CLS]) as rec:
            model(torch.from_numpy(f[..., :p]).to(dev), v=torch.from_numpy(v[..., :p]).to(dev),
                  mask=torch.from_numpy(m[..., :p]).to(dev))
        out.append(rec.acts[CLS][0].float().cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    main()
