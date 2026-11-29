#!/usr/bin/env python3
"""Amended learned-feature criterion (DECISIONS.md, 2026-10-29): p-values for (a) and (b), BH across latents.

For one hook and one tested variant, over every latents x k config, the
seed-0 SAE's eligible latents (held-out frequency >= 1e-4) get
  (a) p_a = max(p_i, p_ii) for the causal statistic of criteria.py (mean over
      up to 256 firing held-out jets of the mean over classes of |Delta logit|):
      (i) directions drawn from the activation covariance, v ~ Sigma^{1/2} g,
      with the latent's own coefficients, by sequential Monte Carlo;
      (ii) the 499 frequency-nearest eligible latents of the shuffled-control
      SAEs (seeds 1 and 2) of the same config, each ablated in the same way;
  (b) p-values of best |Spearman| and EFP R^2 against the 499 frequency-nearest
      eligible latents of each control's seeds 1 and 2;
and Benjamini-Hochberg (and Benjamini-Yekutieli) decisions at q = 0.05 over
all of them. --test kin is the real run (with (c) read from criteria.py's
CSVs); --test kin_shuffled / kin_random are the calibration runs.
The Monte Carlo resolution (499 draws / pool latents, seeds 1 and 2 above) is
set by --n-null-max, --m-pool and --pool-seeds; the resolution amendment
(DECISIONS.md, 2026-10-30) uses 4999, 4999 and seeds 1-8.

ParT is split at the hooked block: the blocks up to it run once per chunk of
jets (grouped by length, padding is masked), the rest once per direction.

Example:
    python3 scripts/criteria_fdr.py --hook blocks.7 --test kin_shuffled --device cuda -o runs/criteria_fdr
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from criteria import (MIN_FREQ, N_JETS_ABLATE, N_MATCH, alignment_scores, load_heldout,  # noqa: E402
                      load_heldout_inputs, load_sae, matched_threshold, sparse_codes)
from jetsae.model import load_part  # noqa: E402

TESTS = ["kin", "kin_shuffled", "kin_random"]
POOL_SEEDS = (1, 2)  # --pool-seeds; 1-8 for the resolution amendment (DECISIONS.md, 2026-10-30)
M_POOL = 499       # --m-pool: frequency-matched pool latents per tested latent (p floor 1/(M+1)); 4999 amended
H_STOP = 10        # sequential Monte Carlo stops after this many null values >= observed
N_NULL_MAX = 499   # --n-null-max: ... or after this many draws (p floor 1/(N+1)); 4999 amended
ALPHA = Q = 0.05
CHUNK_JETS = 64
REPLICA_BUDGET = 64 * 128 * 128 * 32  # jets x P^2 per suffix call
MODEL = {"kin": "kin", "kin_shuffled": "kin", "kin_random": "kin_random"}
ACTS = {"kin": "kin", "kin_shuffled": "kin", "kin_random": "kin_random", "kin_random_shuffled": "kin_random"}
A_POOL = {"kin": "kin_shuffled", "kin_shuffled": "kin_shuffled", "kin_random": "kin_random_shuffled"}
# (b) controls; for a control the first is the other control (the calibration), the second itself (a sanity check)
B_CONTROLS = {"kin": ["kin_random", "kin_shuffled"], "kin_random": ["kin_shuffled", "kin_random"],
              "kin_shuffled": ["kin_random", "kin_shuffled"]}


class SplitPart:
    """ParT_kin forward split after block `hook`; prefix(x) then suffix(h) reproduces model(x)."""

    def __init__(self, model, hook):
        self.m, self.n_pre = model, int(hook.split(".")[1]) + 1

    @torch.no_grad()
    def prefix(self, x, v, mask):
        m = self.m
        x, v, mask, _ = m.trimmer(x, v, mask, None)
        pm = ~mask.squeeze(1)
        h = m.embed(x).masked_fill(~mask.permute(2, 0, 1), 0)  # (P, N, C)
        attn = m.pair_embed(v, None).view(-1, v.size(-1), v.size(-1))
        for b in m.blocks[:self.n_pre]:
            h = b(h, x_cls=None, padding_mask=pm, attn_mask=attn)
        return h, pm, attn

    @torch.no_grad()
    def suffix(self, h, pm, attn, reps=1):
        m = self.m
        pm = pm.repeat(reps, 1)
        rest = m.blocks[self.n_pre:]
        if len(rest):
            attn = attn.repeat(reps, 1, 1)
        for b in rest:
            h = b(h, x_cls=None, padding_mask=pm, attn_mask=attn)
        cls = m.cls_token.expand(1, h.size(1), -1)
        for b in m.cls_blocks:
            cls = b(h, x_cls=cls, padding_mask=pm)
        return m.fc(m.norm(cls).squeeze(0))


def coefficients(sae, latent, h, mask):
    """scale x z_latent per token (N, P), as criteria.Ablator: zero where the latent is not in the top k."""
    x = h.transpose(0, 1)
    mean = torch.from_numpy(sae.norm_mean.astype(np.float32)).to(x.device)
    pre = torch.relu(sae.enc((x - mean) / sae.norm_scale - sae.b_dec))
    kth = pre.topk(sae.k, dim=-1).values[..., -1]
    z = torch.where((pre[..., latent] >= kth) & (pre[..., latent] > 0), pre[..., latent], 0) * mask
    return sae.norm_scale * z


class Engine:
    def __init__(self, model, hook, inputs, device):
        self.part, self.dev = SplitPart(model, hook), device
        self.feats, self.vecs, self.mask, self.label = inputs
        self.n_part = self.mask[:, 0].sum(1).astype(int)

    def prepare(self, jets, sae, latent):
        """Per chunk of jets of similar length: prefix state, coefficients, clean logits, labels."""
        jets = jets[np.argsort(self.n_part[jets], kind="stable")]
        chunks = []
        for s in range(0, len(jets), CHUNK_JETS):
            sel = jets[s:s + CHUNK_JETS]
            p = int(self.n_part[sel].max())
            x, v, mk = (torch.from_numpy(np.ascontiguousarray(a[sel][..., :p])).to(self.dev)
                        for a in (self.feats, self.vecs, self.mask))
            h, pm, attn = self.part.prefix(x, v, mk)
            with torch.no_grad():
                coef = coefficients(sae, latent, h, mk[:, 0])
            clean = self.part.suffix(h, pm, attn)
            chunks.append((h, pm, attn, coef, clean, torch.from_numpy(self.label[sel].astype(np.int64)).to(self.dev)))
        return chunks

    @torch.no_grad()
    def stats(self, chunks, dirs):
        """Mean |Delta logit| (R,) and accuracy change (R,) for unit directions dirs (R, C)."""
        R = len(dirs)
        tot, acc = torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64)
        n = acc0 = 0
        for h, pm, attn, coef, clean, lab in chunks:
            P, nj, C = h.shape
            r_max = max(1, REPLICA_BUDGET // (nj * P * P))
            for a in range(0, R, r_max):
                d = dirs[a:a + r_max]
                r = len(d)
                hh = (h[:, None] - coef.T[:, None, :, None] * d[None, :, None, :]).reshape(P, r * nj, C)
                out = self.part.suffix(hh, pm, attn, r).reshape(r, nj, -1)
                tot[a:a + r] += (out - clean[None]).abs().mean(2).sum(1).double().cpu()
                acc[a:a + r] += (out.argmax(2) == lab[None]).sum(1).double().cpu()
            n += nj
            acc0 += int((clean.argmax(1) == lab).sum())
        return (tot / n).numpy(), ((acc - acc0) / n).numpy()


def firing_jets(idx, val, jet_h, jet_order, rank_of, n_latents, n_max=N_JETS_ABLATE):
    """For each latent, the first n_max held-out jets (in the fixed order) where it fires on some token."""
    n_jets = len(jet_order)
    flat_i, flat_v = idx.reshape(-1).numpy().astype(np.int64), val.reshape(-1).numpy()
    on = flat_v > 0
    key = np.unique(flat_i[on] * n_jets + rank_of[np.repeat(jet_h, idx.shape[1])[on]])
    lat, rk = key // n_jets, key % n_jets
    starts = np.searchsorted(lat, np.arange(n_latents + 1))
    return [jet_order[rk[starts[i]:min(starts[i] + n_max, starts[i + 1])]] for i in range(n_latents)]


@torch.no_grad()
def cov_sqrt(acts, device, batch=262144):
    """Symmetric square root of the covariance of (T, C) activations, float32 on device."""
    C = acts.shape[1]
    s1, s2 = torch.zeros(C, dtype=torch.float64, device=device), torch.zeros(C, C, dtype=torch.float64, device=device)
    for a in range(0, len(acts), batch):
        x = torch.from_numpy(acts[a:a + batch]).to(device).double()
        s1 += x.sum(0)
        s2 += x.T @ x
    mu = s1 / len(acts)
    w, u = torch.linalg.eigh(s2 / len(acts) - torch.outer(mu, mu))
    return (u * w.clamp(min=0).sqrt()) @ u.T


def null_i(engine, chunks, t_obs, sqrt_cov, rng):
    """Besag-Clifford sequential p-value of t_obs against covariance-shaped random directions."""
    draws = exceed = 0
    batch = 20
    while draws < N_NULL_MAX and exceed < H_STOP:
        nb = min(batch, N_NULL_MAX - draws)
        g = torch.from_numpy(rng.standard_normal((nb, sqrt_cov.shape[0])).astype(np.float32)).to(sqrt_cov.device)
        v = g @ sqrt_cov.float()
        t, _ = engine.stats(chunks, v / v.norm(dim=1, keepdim=True))
        for x in t:
            draws += 1
            exceed += int(x >= t_obs)
            if exceed == H_STOP:
                break
        batch = min(2 * batch, 160)
    p = H_STOP / draws if exceed >= H_STOP else (exceed + 1) / (N_NULL_MAX + 1)
    return p, draws, exceed


def matched_p(freq_t, score_t, freq_pool, score_pool, m=None):
    """(1 + #{matched pool >= observed}) / (M + 1) over the m pool latents nearest in log10 frequency."""
    m, lf = m or M_POOL, np.log10(freq_pool)
    p, used = np.ones(len(freq_t)), np.zeros(len(freq_t), dtype=int)
    for i, (f, s) in enumerate(zip(freq_t, score_t)):
        near = np.argsort(np.abs(lf - np.log10(f)), kind="stable")[:m]
        p[i], used[i] = (1 + (score_pool[near] >= s).sum()) / (len(near) + 1), len(near)
    return p, used


def bh(p, q=Q, dependence=False):
    """Benjamini-Hochberg rejections (Benjamini-Yekutieli with dependence=True)."""
    m = len(p)
    if not m:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    thr = q * np.arange(1, m + 1) / m / ((1 / np.arange(1, m + 1)).sum() if dependence else 1)
    ok = np.flatnonzero(p[order] <= thr)
    rej = np.zeros(m, dtype=bool)
    if len(ok):
        rej[order[:ok[-1] + 1]] = True
    return rej


def sae_path(saes, v, hook, L, k, s):
    return Path(saes, f"{v}_{hook}_L{L}_k{k}_s{s}.pt")


def pool_stats(engine, saes, pool, hook, L, k, acts, H, jet_order, rank_of, dev, cache_dir, limit=None):
    """Causal statistic of every eligible latent of the pool SAEs (POOL_SEEDS); cached per hook x config x seed."""
    freqs, ts, t0 = [], [], time.time()
    for s in POOL_SEEDS:
        cache = None if cache_dir is None else cache_dir / f"pool_{pool}_{hook}_L{L}_k{k}_s{s}.npz"
        if cache is not None and cache.exists():
            d = np.load(cache)
            freqs.append(d["freq"])
            ts.append(d["t"])
            continue
        sae, _ = load_sae(sae_path(saes, pool, hook, L, k, s), dev)
        idx, val = sparse_codes(sae, acts, dev)
        freq = np.bincount(idx.reshape(-1)[val.reshape(-1) > 0].long().numpy(), minlength=L) / H["n_tok"]
        jets = firing_jets(idx, val, H["jet_h"], jet_order, rank_of, L)
        elig = np.flatnonzero(freq >= MIN_FREQ)[:limit]
        d0 = sae.dec.weight.detach()
        t_s = np.zeros(len(elig))
        for j, i in enumerate(elig):
            chunks = engine.prepare(jets[i], sae, int(i))
            t_s[j] = engine.stats(chunks, (d0[:, i] / d0[:, i].norm())[None])[0][0]
        freqs.append(freq[elig])
        ts.append(t_s)
        if cache is not None:
            np.savez(cache, freq=freq[elig], t=t_s)
        del sae, idx, val
    freqs, ts = np.concatenate(freqs), np.concatenate(ts)
    print(f"  pool {pool} L{L} k{k} seeds {POOL_SEEDS}: {len(ts)} latents ({time.time() - t0:.0f} s)", flush=True)
    return freqs, ts


def main():
    global POOL_SEEDS, M_POOL, N_NULL_MAX
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", required=True)
    ap.add_argument("--test", required=True, choices=TESTS)
    ap.add_argument("--tokens", default="runs/tokens")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--jetclass", default="data/jetclass")
    ap.add_argument("--wp1", default="runs/kin")
    ap.add_argument("--prereg", default="runs/criteria", help="criteria.py outputs, for (c)")
    ap.add_argument("--configs", nargs="*", default=None, help="latents:k pairs (default: all six)")
    ap.add_argument("--sample", type=int, default=200, metavar="N",
                    help="calibration runs (control variants): a fixed random N eligible latents per config, 0 = all")
    ap.add_argument("--pool-seeds", type=int, nargs="+", default=list(POOL_SEEDS))
    ap.add_argument("--m-pool", type=int, default=M_POOL)
    ap.add_argument("--n-null-max", type=int, default=N_NULL_MAX)
    ap.add_argument("--smoke", type=int, default=0, metavar="N",
                    help="checks and timing only: N latents per SAE, no p-values printed, nothing cached")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    POOL_SEEDS, M_POOL, N_NULL_MAX = tuple(args.pool_seeds), args.m_pool, args.n_null_max
    dev, v, hook = args.device, args.test, args.hook
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    H = load_heldout(Path(args.tokens), Path(args.saes), Path(args.wp1), hook)
    acts = dict(H["acts"])
    n_jets = H["n_jets"]
    jet_order = np.random.default_rng(0).permutation(n_jets)
    rank_of = np.empty(n_jets, dtype=np.int64)
    rank_of[jet_order] = np.arange(n_jets)
    inputs = load_heldout_inputs(Path(args.jetclass), H["files"], H["n_per"], H["held_jets"])
    model = load_part("kin", root / "models", dev, random_init_seed=0 if MODEL[v] == "kin_random" else None)
    engine = Engine(model, hook, inputs, dev)
    sqrt_cov = cov_sqrt(acts[ACTS[v]], dev)
    print(f"hook {hook}, test {v}: {H['n_tok']} held-out tokens in {n_jets} jets; ablation in {MODEL[v]}, "
          f"(a) pool {A_POOL[v]} seeds {POOL_SEEDS}, (b) controls {B_CONTROLS[v]}, M {M_POOL}, null (i) up to "
          f"{N_NULL_MAX} draws ({time.time() - t_start:.0f} s)",
          flush=True)

    if args.smoke:
        smoke_checks(engine, model, inputs, acts[ACTS[v]], H, hook, dev)

    configs = ([tuple(map(int, c.split(":"))) for c in args.configs] if args.configs else
               [(L, k) for L in (1024, 4096) for k in (8, 16, 32)])
    rows = []
    for L, k in configs:
        t0 = time.time()
        sae, _ = load_sae(sae_path(args.saes, v, hook, L, k, 0), dev)
        sc = alignment_scores(sae, acts[ACTS[v]], H, dev)
        elig = np.flatnonzero(sc["eligible"])
        if v != "kin" and not args.smoke and 0 < args.sample < len(elig):
            elig = np.sort(np.random.default_rng([TESTS.index(v), L, k]).choice(elig, args.sample, replace=False))
        if args.smoke:
            if v == "kin":  # latents criteria.py ablated, to compare the statistic
                ref = {int(r["latent"]): r for r in csv.DictReader(open(Path(args.prereg, f"{hook}_L{L}_k{k}.csv")))}
                elig = np.array([i for i in elig if ref.get(int(i), {}).get("ablated") == "True"], dtype=int)
            elig = elig[:args.smoke]
        cols = {}

        # (b)
        for c in B_CONTROLS[v]:
            pf, ps, pr = [], [], []
            for s in POOL_SEEDS:
                csae, _ = load_sae(sae_path(args.saes, c, hook, L, k, s), dev)
                cs = alignment_scores(csae, acts[ACTS[c]], H, dev)
                e = cs["eligible"]
                pf.append(cs["freq"][e])
                ps.append(cs["spear"][e])
                pr.append(cs["r2"][e])
                del csae, cs
            pf, ps, pr = map(np.concatenate, (pf, ps, pr))
            cols[f"p_spear_{c}"], cols[f"m_b_{c}"] = matched_p(sc["freq"][elig], sc["spear"][elig], pf, ps)
            cols[f"p_r2_{c}"], _ = matched_p(sc["freq"][elig], sc["r2"][elig], pf, pr)
            ones = np.ones(len(pf), dtype=bool)
            cols[f"prereg_rule_{c}"] = ((sc["spear"][elig] > matched_threshold(sc["freq"][elig], pf, ps, ones)) |
                                        (sc["r2"][elig] > matched_threshold(sc["freq"][elig], pf, pr, ones)))
        if v == "kin":
            p_s = np.maximum(cols["p_spear_kin_random"], cols["p_spear_kin_shuffled"])
            p_r = np.maximum(cols["p_r2_kin_random"], cols["p_r2_kin_shuffled"])
        else:
            c = B_CONTROLS[v][0]
            p_s, p_r = cols[f"p_spear_{c}"], cols[f"p_r2_{c}"]
            cols["p_b_self"] = np.minimum(1, 2 * np.minimum(cols[f"p_spear_{v}"], cols[f"p_r2_{v}"]))
        cols["p_b"] = np.minimum(1, 2 * np.minimum(p_s, p_r))
        t_b = time.time() - t0

        # (a)
        pool_f, pool_t = pool_stats(engine, args.saes, A_POOL[v], hook, L, k, acts[ACTS[A_POOL[v]]], H, jet_order,
                                    rank_of, dev, None if args.smoke else out_dir, limit=args.smoke or None)
        jets = firing_jets(sc["idx"], sc["val"], H["jet_h"], jet_order, rank_of, L)
        d0 = sae.dec.weight.detach()
        t_obs, dacc, n_abl = (np.zeros(len(elig)) for _ in range(3))
        p_i, draws, exceed = np.full(len(elig), np.nan), np.zeros(len(elig), int), np.zeros(len(elig), int)
        ta = time.time()
        for j, i in enumerate(elig):
            chunks = engine.prepare(jets[i], sae, int(i))
            t, da = engine.stats(chunks, (d0[:, i] / d0[:, i].norm())[None])
            t_obs[j], dacc[j], n_abl[j] = t[0], da[0], len(jets[i])
            p_ii_j, _ = matched_p(sc["freq"][[i]], t, pool_f, pool_t)
            if args.smoke and v == "kin":
                continue  # no real-latent p-values before the calibration is accepted
            if v != "kin" or p_ii_j[0] <= ALPHA:
                rng = np.random.default_rng([TESTS.index(v), int(hook.split(".")[1]), L, k, int(i)])
                p_i[j], draws[j], exceed[j] = null_i(engine, chunks, t[0], sqrt_cov, rng)
            del chunks
        p_ii, m_ii = matched_p(sc["freq"][elig], t_obs, pool_f, pool_t)
        cols.update(mean_abs_dlogit=t_obs, delta_acc=dacc, n_jets_ablated=n_abl, p_i=p_i, null_draws=draws,
                    null_exceed=exceed, p_ii=p_ii, m_ii=m_ii, p_a=np.fmax(p_i, p_ii))
        t_a = time.time() - ta

        if args.smoke:
            print(f"smoke L{L} k{k}: {len(elig)} latents, (b) {t_b:.0f} s, (a) {t_a:.1f} s"
                  + ("" if v == "kin" else f", null draws {draws.tolist()}"), flush=True)
            if v == "kin":
                for j, i in enumerate(elig):
                    r = ref.get(int(i), {})
                    if r.get("ablated") == "True":
                        print(f"  latent {i}: mean |dlogit| split engine {t_obs[j]:.6f} vs criteria.py "
                              f"{float(r['mean_abs_dlogit']):.6f}; jets {n_abl[j]:.0f} vs {r['n_jets_ablated']}")
            continue

        pass_c = partner = np.full(len(elig), np.nan)
        if v == "kin":
            ref = {int(r["latent"]): r for r in csv.DictReader(open(Path(args.prereg, f"{hook}_L{L}_k{k}.csv")))}
            if set(ref) != set(int(i) for i in elig):
                sys.exit(f"eligible latents differ from {args.prereg} for L{L} k{k}")
            pass_c = np.array([ref[int(i)]["pass_c"] == "True" for i in elig])
            partner = np.array([float(ref[int(i)]["partner_cos"]) for i in elig])
        for j, i in enumerate(elig):
            rows.append(dict(variant=v, hook=hook, latents=L, k=k, latent=int(i), freq=float(sc["freq"][i]),
                             best_spearman=float(sc["spear"][i]), best_observable=sc["best_obs"][i],
                             r2_efp=float(sc["r2"][i]), **{c: val[j].item() for c, val in cols.items()},
                             partner_cos=partner[j], pass_c=pass_c[j]))
        print(f"L{L} k{k}: {len(elig)} latents, (b) {t_b:.0f} s, (a) {t_a:.0f} s, "
              f"null (i) draws {int(draws.sum())} ({time.time() - t0:.0f} s)", flush=True)

    if args.smoke:
        print(f"smoke done ({time.time() - t_start:.0f} s)")
        return

    # BH / BY over the hook x variant family
    p_a, p_b = np.array([r["p_a"] for r in rows]), np.array([r["p_b"] for r in rows])
    dec = dict(bh_a=bh(p_a), by_a=bh(p_a, dependence=True), bh_b=bh(p_b), by_b=bh(p_b, dependence=True))
    for j, r in enumerate(rows):
        r.update({key: bool(val[j]) for key, val in dec.items()})
        if v == "kin":
            r["learned"] = bool(r["bh_a"] and r["bh_b"] and r["pass_c"])
            r["learned_by"] = bool(r["by_a"] and r["by_b"] and r["pass_c"])
    with open(out_dir / f"{v}_{hook}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for key in [(L, k) for L, k in configs] + ["all"]:
        rs = [r for r in rows if key == "all" or (r["latents"], r["k"]) == key]
        s = dict(config=key if key == "all" else f"L{key[0]} k{key[1]}", n=len(rs))
        frac = lambda col: float(np.mean([r[col] <= ALPHA for r in rs])) if rs else float("nan")  # noqa: E731
        s.update(a_p_i=frac("p_i"), a_p_ii=frac("p_ii"), a_p_a=frac("p_a"), bh_a=sum(r["bh_a"] for r in rs),
                 by_a=sum(r["by_a"] for r in rs))
        for c in B_CONTROLS[v]:
            s[f"b_spear_{c}"], s[f"b_r2_{c}"] = frac(f"p_spear_{c}"), frac(f"p_r2_{c}")
            s[f"b_prereg_rule_{c}"] = float(np.mean([r[f"prereg_rule_{c}"] for r in rs])) if rs else float("nan")
        s.update(b_p_b=frac("p_b"), bh_b=sum(r["bh_b"] for r in rs), by_b=sum(r["by_b"] for r in rs))
        if v == "kin":
            s.update(pass_c=sum(bool(r["pass_c"]) for r in rs), learned=sum(r["learned"] for r in rs),
                     learned_by=sum(r["learned_by"] for r in rs))
        else:
            s["b_p_b_self"] = frac("p_b_self")
        summary.append(s)
    with open(out_dir / f"{v}_{hook}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("\n| " + " | ".join(summary[0]) + " |\n|" + "---|" * len(summary[0]))
    for s in summary:
        print("| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in s.values()) + " |")
    print(f"total {time.time() - t_start:.0f} s")


def smoke_checks(engine, model, inputs, acts, H, hook, dev):
    """The split forward reproduces model(x); its block output reproduces the stored activations."""
    feats, vecs, mask, _ = inputs
    sel = np.arange(64)
    p = int(mask[sel, 0].sum(1).max())
    x, v, m = (torch.from_numpy(np.ascontiguousarray(a[sel][..., :p])).to(dev) for a in (feats, vecs, mask))
    with torch.no_grad():
        full = model(x, v=v, mask=m)
        h, pm, attn = engine.part.prefix(x, v, m)
        split = engine.part.suffix(h, pm, attn)
        rep = engine.part.suffix(h.repeat(1, 3, 1), pm, attn, 3).reshape(3, len(sel), -1)
    print(f"smoke: split vs full forward max |diff| {float((split - full).abs().max()):.2e}, "
          f"replicated {float((rep - full[None]).abs().max()):.2e}")
    tok = np.flatnonzero(np.isin(H["jet_h"], sel))
    jet, slot = H["jet_h"][tok], H["meta"]["tok_slot"][tok].astype(np.int64)
    hb = h.transpose(0, 1)[torch.from_numpy(jet), torch.from_numpy(slot)].cpu().numpy()
    ref = acts[tok].astype(np.float32)
    print(f"smoke: block output vs stored float16 activations: max |diff| {np.abs(hb - ref).max():.3e}, "
          f"max |act| {np.abs(ref).max():.1f}")
    lens = engine.n_part
    print(f"smoke: held-out jets have {lens.min()}-{lens.max()} particles, mean {lens.mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
