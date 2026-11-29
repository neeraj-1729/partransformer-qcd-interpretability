#!/usr/bin/env python3
"""Apply the pre-registered learned-feature criterion (PLAN.md section 4) to per-particle SAEs.

For one hook and each latents x k config found in --saes, with SAEs
{kin,kin_random,kin_shuffled}_{hook}_L{latents}_k{k}_s{0,1,2}.pt:
  (c) replication: seed-0 kin latents with a live partner at decoder |cos| > 0.9
      in seed 1 or 2, and the config's replication rate above both controls';
  (b) physics alignment: best |Spearman| (token-level with particle
      observables, or per-jet sum with jet observables) and cross-validated
      ridge R^2 of the per-jet sum on log EFPs, against the 95th percentile of
      the 50 frequency-matched live latents of each control;
  (a) causal: ablation of the latent's decoded contribution in ParT_kin vs 19
      random directions with the same per-token coefficients, for latents
      passing (b) and (c) and 100 random other live latents.
Writes one CSV row per evaluated kin latent and prints a summary table.

Example:
    python3 scripts/criteria.py --hook blocks.7 --device cuda -o runs/criteria
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part  # noqa: E402
from jetsae.sae import TopKSAE  # noqa: E402

VARIANTS = ["kin", "kin_random", "kin_shuffled"]
MIN_FREQ = 1e-4      # latents rarer than this on held-out tokens are not evaluated
N_MATCH = 50         # frequency-matched control latents per kin latent
N_JETS_ABLATE = 256  # held-out jets per ablated latent
N_NULL = 19          # random directions per ablated latent (one-sided p = 1 / (N_NULL + 1))
N_REFERENCE = 100    # random live latents per SAE also ablated, for reference
ALPHAS = (1e-2, 1e-1, 1, 10, 100, 1000)
PID = ["charged_hadron", "neutral_hadron", "photon", "electron", "muon"]


def load_sae(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"])
    sae.load_state_dict(ck["state_dict"])
    sae.norm_mean, sae.norm_scale = ck["norm_mean"], float(ck["norm_scale"])
    return sae.to(device).eval(), ck


@torch.no_grad()
def sparse_codes(sae, acts, device, batch=65536):
    """Top-k codes of (T, d) activations as (T, k) latent indices and values."""
    mean = torch.from_numpy(sae.norm_mean.astype(np.float32)).to(device)
    idx, val = [], []
    for s in range(0, len(acts), batch):
        x = (torch.from_numpy(acts[s:s + batch]).to(device).float() - mean) / sae.norm_scale
        pre = torch.relu(sae.enc(x - sae.b_dec))
        top = pre.topk(sae.k, dim=-1)
        idx.append(top.indices.int().cpu())
        val.append(top.values.cpu())
    return torch.cat(idx), torch.cat(val)


def _std_ranks(r):
    r = r - r.mean(0)
    return r / r.norm(dim=0).clamp(min=1e-12)


@torch.no_grad()
def best_spearman(dense_fn, n_latents, obs_ranks, device, chunk=256):
    """Max |Spearman| over observables for each latent column; dense_fn(a, b) -> (n, b - a) >= 0 tensor.

    Ranks are tie-averaged for the zeros (the only ties of a latent); obs_ranks
    (n, n_obs) are already tie-averaged.
    """
    ro = _std_ranks(torch.from_numpy(obs_ranks).to(device).double())
    best = torch.zeros(n_latents, dtype=torch.float64)
    arg = torch.zeros(n_latents, dtype=torch.long)
    for a in range(0, n_latents, chunk):
        z = dense_fn(a, min(a + chunk, n_latents))
        n = len(z)
        order = z.argsort(dim=0)
        r = torch.empty_like(z, dtype=torch.float64)
        r.scatter_(0, order, torch.arange(1, n + 1, device=device, dtype=torch.float64)[:, None].expand_as(r))
        n0 = (z == 0).sum(0).double()
        r = torch.where(z == 0, (n0 + 1) / 2, r)
        rho = (_std_ranks(r).T @ ro).abs()
        rho[n0 == n] = 0
        m = rho.max(1)
        best[a:a + len(m.values)], arg[a:a + len(m.values)] = m.values.cpu(), m.indices.cpu()
    return best.numpy(), arg.numpy()


@torch.no_grad()
def ridge_cv_r2(Y, X, device, folds=5, seed=0):
    """Per column of Y (n, L): best over ALPHAS of the mean k-fold R^2 of a ridge fit on standardised X."""
    X = torch.from_numpy(X).to(device).double()
    Y = Y.to(device).double()
    fold = torch.from_numpy(np.random.default_rng(seed).permutation(len(X)) % folds).to(device)
    r2 = torch.zeros(len(ALPHAS), Y.shape[1], dtype=torch.float64, device=device)
    for f in range(folds):
        tr, te = fold != f, fold == f
        mx, sx = X[tr].mean(0), X[tr].std(0).clamp(min=1e-12)
        xtr, xte = (X[tr] - mx) / sx, (X[te] - mx) / sx
        my = Y[tr].mean(0)
        u, s, vt = torch.linalg.svd(xtr, full_matrices=False)
        uty = u.T @ (Y[tr] - my)
        sst = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
        for i, alpha in enumerate(ALPHAS):
            pred = xte @ (vt.T @ ((s / (s ** 2 + alpha))[:, None] * uty)) + my
            r2[i] += torch.where(sst > 0, 1 - ((Y[te] - pred) ** 2).sum(0) / sst.clamp(min=1e-300), 0) / folds
    return r2.max(0).values.cpu().numpy()


def replication_rate(decs, lives, threshold=0.9):
    """Mean over ordered seed pairs of the fraction of live latents with a live partner (summarise_saes.py)."""
    rates = []
    for a in decs:
        for b in decs:
            if a != b:
                rates.append(float((partner_cos(decs[a], decs[b], lives[b])[lives[a]] > threshold).mean()))
    return float(np.mean(rates))


def partner_cos(dec_a, dec_b, live_b):
    """For each latent of a: max |cos| with a live latent of b."""
    a = dec_a / np.linalg.norm(dec_a, axis=0)
    b = dec_b[:, live_b] / np.linalg.norm(dec_b[:, live_b], axis=0)
    return np.abs(a.T @ b).max(1) if b.shape[1] else np.zeros(a.shape[1])


def matched_threshold(freq_kin, freq_ctl, score_ctl, eligible_ctl):
    """95th percentile of score_ctl over the N_MATCH eligible control latents nearest in log10 frequency."""
    lf = np.log10(freq_ctl[eligible_ctl])
    sc = score_ctl[eligible_ctl]
    out = np.full(len(freq_kin), np.inf)
    for i, f in enumerate(freq_kin):
        if f > 0 and len(lf):
            near = np.argsort(np.abs(lf - np.log10(f)), kind="stable")[:N_MATCH]
            out[i] = np.percentile(sc[near], 95)
    return out


class Ablator:
    """Runs ParT_kin with a latent's contribution (or random directions with the same coefficients) removed."""

    def __init__(self, model, hook, device):
        self.model, self.device = model, device
        self.block = model.blocks[int(hook.split(".")[1])]
        self.edit = None
        self.block.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if self.edit is None:
            return None
        sae, latent, dirs, n_jets, mask = self.edit
        x = out[:, :n_jets].transpose(0, 1)  # (N, P, C), identical in every replica
        mean = torch.from_numpy(sae.norm_mean.astype(np.float32)).to(x.device)
        pre = torch.relu(sae.enc((x - mean) / sae.norm_scale - sae.b_dec))
        kth = pre.topk(sae.k, dim=-1).values[..., -1]
        z = torch.where((pre[..., latent] >= kth) & (pre[..., latent] > 0), pre[..., latent], 0) * mask
        coef = sae.norm_scale * z  # (N, P)
        reps = out.shape[1] // n_jets
        delta = -(coef[None, :, :, None] * dirs[:reps, None, None, :])  # (R, N, P, C)
        return out + delta.reshape(-1, *delta.shape[2:]).transpose(0, 1)

    @torch.no_grad()
    def __call__(self, feats, vecs, mask, sae=None, latent=None, dirs=None, chunk=5):
        x, v, m = (torch.from_numpy(a).to(self.device) for a in (feats, vecs, mask))
        if sae is None:
            self.edit = None
            return self.model(x, v=v, mask=m).cpu().numpy()
        outs = []
        for a in range(0, len(dirs), chunk):
            d = dirs[a:a + chunk]
            self.edit = (sae, latent, d, len(x), m[:, 0])
            r = len(d)
            outs.append(self.model(x.repeat(r, 1, 1), v=v.repeat(r, 1, 1), mask=m.repeat(r, 1, 1))
                        .reshape(r, len(x), -1).cpu().numpy())
        self.edit = None
        return np.concatenate(outs)  # (R, N, 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", required=True)
    ap.add_argument("--tokens", default="runs/tokens")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--jetclass", default="data/jetclass")
    ap.add_argument("--wp1", default="runs/kin", help="extract.py outputs of the same files (EFPs, jet observables)")
    ap.add_argument("--configs", nargs="*", default=None, help="latents:k pairs (default: every complete set)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    dev = args.device
    root = Path(__file__).resolve().parent.parent
    t_start = time.time()

    H = load_heldout(Path(args.tokens), Path(args.saes), Path(args.wp1), args.hook)
    files, n_per, held_jets, acts, jet_h = H["files"], H["n_per"], H["held_jets"], H["acts"], H["jet_h"]
    n_jets, n_tok = H["n_jets"], H["n_tok"]
    print(f"hook {args.hook}: {n_tok} held-out tokens in {n_jets} held-out jets; observables: "
          f"{len(H['tok_names'])} per particle, {len(H['jet_obs_names'])} per jet, {H['log_efp'].shape[1]} EFPs "
          f"({time.time() - t_start:.0f} s)", flush=True)

    # --- configs ---
    name_re = re.compile(rf"(?P<v>{'|'.join(VARIANTS)})_{re.escape(args.hook)}_L(?P<L>\d+)_k(?P<k>\d+)_s(?P<s>\d+)\.pt$")
    found = {}
    for p in Path(args.saes).glob(f"*_{args.hook}_L*.pt"):
        m = name_re.match(p.name)
        if m:
            found.setdefault((int(m["L"]), int(m["k"])), {})[(m["v"], int(m["s"]))] = p
    want = [tuple(map(int, c.split(":"))) for c in args.configs] if args.configs else sorted(found)
    configs = [c for c in want if all((v, s) in found.get(c, {}) for v in VARIANTS for s in (0, 1, 2))]
    print("complete configs:", configs, "| incomplete:", [c for c in want if c not in configs], flush=True)

    ablator, jet_inputs = None, None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for L, k in configs:
        t0 = time.time()
        paths = found[(L, k)]
        # (c) replication
        rates, kin_partner = {}, None
        for v in VARIANTS:
            decs, lives = {}, {}
            for s in (0, 1, 2):
                ck = torch.load(paths[(v, s)], map_location="cpu", weights_only=False)
                decs[s], lives[s] = ck["state_dict"]["dec.weight"].numpy(), np.asarray(ck["heldout_freq"]) > 0
            rates[v] = replication_rate(decs, lives)
            if v == "kin":
                kin_partner = np.maximum(partner_cos(decs[0], decs[1], lives[1]), partner_cos(decs[0], decs[2], lives[2]))
        gate = rates["kin"] > max(rates["kin_random"], rates["kin_shuffled"])

        # (b) alignment scores of the seed-0 SAEs on held-out data
        scores = {}
        for v in VARIANTS:
            sae, _ = load_sae(paths[(v, 0)], dev)
            scores[v] = alignment_scores(sae, acts[v], H, dev)
        kv = scores["kin"]
        thr = {(c, s): matched_threshold(kv["freq"], scores[c]["freq"], scores[c][s], scores[c]["eligible"])
               for c in ("kin_random", "kin_shuffled") for s in ("spear", "r2")}
        pass_spear = (kv["spear"] > thr[("kin_random", "spear")]) & (kv["spear"] > thr[("kin_shuffled", "spear")])
        pass_r2 = (kv["r2"] > thr[("kin_random", "r2")]) & (kv["r2"] > thr[("kin_shuffled", "r2")])
        elig = kv["eligible"]
        pass_b = elig & (pass_spear | pass_r2)
        pass_c = elig & (kin_partner > 0.9) & gate

        # (a) causal ablation
        rng = np.random.default_rng(0)
        others = np.flatnonzero(elig & ~(pass_b & pass_c))
        reference = rng.choice(others, min(N_REFERENCE, len(others)), replace=False) if len(others) else []
        to_ablate = sorted({int(i) for i in np.flatnonzero(pass_b & pass_c)} | {int(i) for i in reference})
        if to_ablate and ablator is None:
            ablator = Ablator(load_part("kin", root / "models", dev), args.hook, dev)
            jet_inputs = load_heldout_inputs(Path(args.jetclass), files, n_per, held_jets)
        jet_order = np.random.default_rng(0).permutation(n_jets)
        rank_of = np.empty(n_jets, dtype=np.int64)
        rank_of[jet_order] = np.arange(n_jets)
        abl = {}
        sae_k = kv["sae"]
        idx_np, val_np = kv["idx"].numpy(), kv["val"].numpy()
        t_abl = time.time()
        for latent in to_ablate:
            fires = np.unique(jet_h[((idx_np == latent) & (val_np > 0)).any(1)])
            sel = np.sort(fires[np.argsort(rank_of[fires])[:N_JETS_ABLATE]])
            feats, vecs, mask, label = (a[sel] for a in jet_inputs)
            p = int(mask[:, 0].sum(1).max())
            feats, vecs, mask = feats[..., :p], vecs[..., :p], mask[..., :p]
            dirs = torch.randn(N_NULL + 1, sae_k.dec.weight.shape[0],
                               generator=torch.Generator().manual_seed(latent), dtype=torch.float32)
            dirs[0] = sae_k.dec.weight[:, latent].detach().cpu()
            dirs = (dirs / dirs.norm(dim=1, keepdim=True)).to(dev)
            clean = ablator(feats, vecs, mask)
            ablated = ablator(feats, vecs, mask, sae=sae_k, latent=latent, dirs=dirs)
            dl = np.abs(ablated - clean[None]).mean(axis=(1, 2))  # (20,)
            acc0 = (clean.argmax(1) == label).mean()
            abl[latent] = dict(n_jets_ablated=len(sel), mean_abs_dlogit=float(dl[0]),
                               null_max=float(dl[1:].max()), null_median=float(np.median(dl[1:])),
                               delta_acc=float((ablated[0].argmax(1) == label).mean() - acc0),
                               pass_a=bool(dl[0] > dl[1:].max()))
        rows = []
        for i in np.flatnonzero(elig):
            a = abl.get(int(i), {})
            rows.append(dict(hook=args.hook, latents=L, k=k, latent=int(i), freq=float(kv["freq"][i]),
                             best_spearman=float(kv["spear"][i]), best_observable=kv["best_obs"][i],
                             r2_efp=float(kv["r2"][i]),
                             **{f"thr_{s}_{c}": float(thr[(c, s)][i]) for c in ("kin_random", "kin_shuffled")
                                for s in ("spear", "r2")},
                             pass_b=bool(pass_b[i]), partner_cos=float(kin_partner[i]), pass_c=bool(pass_c[i]),
                             ablated=bool(a), **a,
                             learned=bool(pass_b[i] and pass_c[i] and a.get("pass_a", False))))
        with open(out_dir / f"{args.hook}_L{L}_k{k}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for r in rows for key in r)) or ["latent"])
            w.writeheader()
            w.writerows(rows)
        ref = [abl[int(i)] for i in reference]
        summary.append(dict(
            L=L, k=k, live=int(elig.sum()), rep_kin=rates["kin"], rep_random=rates["kin_random"],
            rep_shuffled=rates["kin_shuffled"], gate=gate, pass_b=int(pass_b.sum()),
            pass_b_spear=int((elig & pass_spear).sum()), pass_b_r2=int((elig & pass_r2).sum()),
            partner=int((elig & (kin_partner > 0.9)).sum()), pass_c=int(pass_c.sum()),
            pass_bc=int((pass_b & pass_c).sum()),
            learned=sum(r["learned"] for r in rows),
            ref_pass_a=f"{sum(r['pass_a'] for r in ref)}/{len(ref)}",
            ref_dlogit=float(np.median([r["mean_abs_dlogit"] for r in ref])) if ref else float("nan"),
            ref_dacc=float(np.median([r["delta_acc"] for r in ref])) if ref else float("nan")))
        print(f"L{L} k{k}: {summary[-1]} ({time.time() - t0:.0f} s, ablation of {len(to_ablate)} latents "
              f"{time.time() - t_abl:.0f} s)", flush=True)

    print(f"\n| hook | L | k | live (freq >= 1e-4) | repl. kin / random / shuffled | gate | (b) pass "
          f"[Spearman, R^2] | (c) partner / pass | (b)&(c) | learned (a,b,c) | reference: (a) pass, "
          f"median mean abs dlogit, median dacc |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        print(f"| {args.hook} | {s['L']} | {s['k']} | {s['live']} | {s['rep_kin']:.1%} / {s['rep_random']:.1%} / "
              f"{s['rep_shuffled']:.1%} | {'yes' if s['gate'] else 'no'} | {s['pass_b']} [{s['pass_b_spear']}, "
              f"{s['pass_b_r2']}] | {s['partner']} / {s['pass_c']} | {s['pass_bc']} | {s['learned']} | "
              f"{s['ref_pass_a']}, {s['ref_dlogit']:.4f}, {s['ref_dacc']:+.4f} |")
    with open(out_dir / f"{args.hook}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"total {time.time() - t_start:.0f} s")


def load_heldout(tokens, saes, wp1_dir, hook):
    """Held-out tokens of kin and kin_random at `hook`, their observables and the held-out jets' observables."""
    files = sorted(Path(tokens, "kin").glob("*.npz"))
    kin, rnd, meta, jet_of, n_per = [], [], {}, [], []
    for f in files:
        d, r = np.load(f), np.load(Path(tokens, "kin_random", f.name))
        kin.append(d["act/" + hook])
        rnd.append(r["act/" + hook])
        for k in d.files:
            if k.startswith("tok_"):
                meta.setdefault(k, []).append(d[k])
        jet_of.append(d["tok_jet"].astype(np.int64) + sum(n_per))
        n_per.append(len(d["label"]))
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    tok_jet = np.concatenate(jet_of)
    ck0 = torch.load(next(Path(saes).glob(f"kin_{hook}_L*_s0.pt")), map_location="cpu", weights_only=False)
    is_train = ck0["is_train"]
    held_jets = np.flatnonzero(~is_train)
    tok_sel = ~is_train[tok_jet]
    acts = {"kin": np.concatenate(kin)[tok_sel], "kin_random": np.concatenate(rnd)[tok_sel]}
    acts["kin_shuffled"] = acts["kin"]  # scored on the real kin activations (PLAN.md)
    del kin, rnd
    meta = {k: v[tok_sel] for k, v in meta.items()}
    jet_h = np.searchsorted(held_jets, tok_jet[tok_sel])  # held-out jet index of each held-out token

    tok_obs = {"pt_fraction": meta["tok_ptfrac"], "pt_rank": meta["tok_rank"], "delta_r": meta["tok_dr"],
               "delta_eta": meta["tok_deta"], "abs_delta_phi": np.abs(meta["tok_dphi"].astype(np.float32)),
               "charge": meta["tok_charge"], "abs_d0": np.abs(meta["tok_d0"].astype(np.float32)),
               **{f"is_{p}": (meta["tok_pid"] == i) for i, p in enumerate(PID)}}
    wp1 = [np.load(Path(wp1_dir, f.name)) for f in files]
    efp = np.concatenate([w["efp"][:n] for w, n in zip(wp1, n_per)])[held_jets]
    jet_names = sorted(k for k in wp1[0].files if k.startswith("obs/"))
    jet_obs = {k[4:]: np.concatenate([w[k][:n] for w, n in zip(wp1, n_per)])[held_jets] for k in jet_names}
    return dict(files=files, n_per=n_per, held_jets=held_jets, acts=acts, meta=meta, jet_h=jet_h,
                n_jets=len(held_jets), n_tok=len(jet_h), tok_names=list(tok_obs), jet_obs_names=list(jet_obs),
                tok_ranks=np.stack([rankdata(np.asarray(v, dtype=np.float64)) for v in tok_obs.values()], 1),
                jet_ranks=np.stack([rankdata(v) for v in jet_obs.values()], 1),
                log_efp=np.log(np.clip(efp, 1e-12, None)))


def alignment_scores(sae, acts, H, device):
    """(b) scores of every latent of one SAE on held-out tokens `acts`, plus its sparse codes."""
    L, k, n_tok, n_jets, dev = sae.enc.out_features, sae.k, H["n_tok"], H["n_jets"], device
    idx, val = sparse_codes(sae, acts, dev)
    flat_i, flat_v = idx.reshape(-1).long(), val.reshape(-1)
    freq = np.bincount(flat_i[flat_v > 0].numpy(), minlength=L) / n_tok
    jet_rep = torch.from_numpy(np.repeat(H["jet_h"], k))
    jsum = torch.zeros(n_jets * L, dtype=torch.float32)
    jsum.index_add_(0, jet_rep * L + flat_i, flat_v)
    jsum = jsum.reshape(n_jets, L)
    tok_rows = torch.arange(n_tok).repeat_interleave(k)

    def dense_tok(a, b):
        sel = (flat_i >= a) & (flat_i < b)
        z = torch.zeros(n_tok, b - a, device=dev)
        z[tok_rows[sel].to(dev), (flat_i[sel] - a).to(dev)] = flat_v[sel].to(dev)
        return z

    sp_tok, arg_tok = best_spearman(dense_tok, L, H["tok_ranks"], dev)
    sp_jet, arg_jet = best_spearman(lambda a, b: jsum[:, a:b].to(dev), L, H["jet_ranks"], dev)
    r2 = ridge_cv_r2(jsum, H["log_efp"], dev)
    best_obs = np.where(sp_tok >= sp_jet, np.array(H["tok_names"], dtype=object)[arg_tok],
                        np.array(H["jet_obs_names"], dtype=object)[arg_jet])
    return dict(freq=freq, spear=np.maximum(sp_tok, sp_jet), r2=r2, best_obs=best_obs, eligible=freq >= MIN_FREQ,
                sae=sae, idx=idx, val=val)


def load_heldout_inputs(jetclass, files, n_per, held_jets):
    """ParT_kin inputs (feats, vectors, mask) and labels of the held-out jets, in global jet order."""
    parts = []
    for f, n in zip(files, n_per):
        d = read_jetclass(jetclass / (f.stem + ".root"), max_jets=n, extra=False)
        feats, vecs, mask = inputs.build_inputs(d["p4"], d["mask"], "kin", jet=d["jet"])
        parts.append((feats, vecs, mask, d["label"]))
    return tuple(np.concatenate([p[i] for p in parts])[held_jets] for i in range(4))


if __name__ == "__main__":
    main()
