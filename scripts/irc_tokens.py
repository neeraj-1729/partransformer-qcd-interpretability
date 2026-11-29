#!/usr/bin/env python3
"""Per-particle IRC test of SAE latents at blocks.7 (WP3i, PLAN.md section 5).

The hardest constituent of each evaluation jet (24,000-24,999 of each file) is split
exactly into two collinear halves, `keep` mass mode (`irc.collinear_split`, WP3d
primary): daughter 1 takes the parent's slot, daughter 2 the first free slot. Jets
already at the 128-particle limit are excluded. ParT_kin (and random-init ParT_kin
for the kin_random SAEs) is run on the unperturbed and the split jets; the seed-0
SAEs of L1024 k8, L4096 k16, L4096 k32 (kin, kin_random, kin_shuffled; kin_shuffled
on the real activations) encode the blocks.7 tokens. Per eligible latent j, over the
jets J_j where it fires on the parent or a daughter:
  A_j = mean |z_d1 + z_d2 - z_p| / mean z_p            (additivity residual)
  C_j = mean over daughters of |z_d - z_p| / mean z_p   (copy residual)
  S_j = mean |dz| on the unchanged particles of the J_j jets / mean z on them (unperturbed)
"additive": A <= 0.1 and S <= 0.1; "copying": C <= 0.1 and S <= 0.1; else "neither".
Latents firing at the parent on fewer than 200 evaluation jets are not classified.
Rules (PLAN.md): (1) fraction additive among classified latents, trained vs each
control, two-sided Fisher, claimed if p <= 0.05 against both, BH over the 3 configs
(on the larger of the two p-values); (2) among classified aligned kin latents (best
|Spearman| >= 0.3), Fisher of "best observable IRC safe" (mass, sdmass, width,
tau1-tau4) vs "additive", BH over the 3 configs.

Example:
    python3 scripts/irc_tokens.py data/jetclass/*.root --device cuda -o runs/irc_tokens
    python3 scripts/irc_tokens.py --rules-only -o runs/irc_tokens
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
from jetsae import groups, inputs, irc  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import ActivationRecorder, load_part  # noqa: E402
from jetsae.sae import TopKSAE  # noqa: E402

HOOK = "blocks.7"
CONFIGS = [(1024, 8), (4096, 16), (4096, 32)]
VARIANTS = ["kin", "kin_random", "kin_shuffled"]
MIN_FREQ = 1e-4
MIN_PARENT_JETS = 200
THRESHOLD = 0.1
SAFE = {"mass", "sdmass", "width", "tau1", "tau2", "tau3", "tau4"}
SUMS = ["n_parent", "n_J", "sum_zp", "sum_add", "sum_copy", "sum_spec_dz", "sum_spec_z", "n_fire_tok"]


def load_sae(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"])
    sae.load_state_dict(ck["state_dict"])
    sae.norm_mean = torch.from_numpy(np.asarray(ck["norm_mean"], dtype=np.float32)).to(device)
    sae.norm_scale = float(ck["norm_scale"])
    return sae.to(device).eval()


@torch.no_grad()
def dense_codes(sae, x):
    """Dense (T, L) top-k codes of tokens x (T, C), as in criteria.py / irc_response.py."""
    top = torch.relu(sae.enc((x - sae.norm_mean) / sae.norm_scale - sae.b_dec)).topk(sae.k, dim=-1)
    z = torch.zeros(len(x), sae.enc.out_features, device=x.device)
    return z.scatter_(1, top.indices, top.values)


def split_jets(p4, mask):
    """Exact keep-mode split of the hardest constituent; returns split p4, mask, ok, parent slot, daughter-2 slot."""
    pt = np.hypot(p4[:, 0], p4[:, 1]) * mask
    parent = pt.argmax(-1)
    n = mask.sum(-1).astype(int)
    p4s, ms, ok = irc.collinear_split(p4, mask, z=0.5, which="hardest", angle=0.0, mass="keep")
    return p4s, ms, ok, parent, n


def feature_check(p4, mask, p4s, ms, parent, d2):
    """Max deviations of the daughters' and spectators' raw ParT_kin inputs from the parent's / their own."""
    raw = inputs.raw_particle_vars(p4, mask, inputs.jet_axis(p4, mask))
    rs = inputs.raw_particle_vars(p4s, ms, inputs.jet_axis(p4s, ms))
    rows = np.arange(len(p4))
    out = {}
    for name in raw:
        par = raw[name][rows, parent]
        for tag, slot in (("d1", parent), ("d2", d2)):
            d = rs[name][rows, slot] - par
            if name in ("part_pt_log", "part_logptrel", "part_e_log", "part_logerel"):
                d = d + np.log(2)  # halved
            out[f"{tag}_{name}"] = float(np.abs(d).max())
        spec = (mask > 0).copy()
        spec[rows, parent] = False
        out[f"spectator_{name}"] = float(np.abs(rs[name][spec] - raw[name][spec]).max())
    return out


class Accumulator:
    """Per-latent sums over jets for one SAE."""

    def __init__(self, L, device):
        self.s = {k: torch.zeros(L, dtype=torch.float64, device=device) for k in SUMS}
        self.n_tok = 0

    @torch.no_grad()
    def add(self, sae, clean, pert, real, parent, d2):
        """clean, pert: (b, P, C) tokens; real: (b, P) clean real slots; parent, d2: (b,) slots."""
        b = len(clean)
        rows = torch.arange(b, device=clean.device)
        zp = dense_codes(sae, clean[rows, parent])
        zd1 = dense_codes(sae, pert[rows, parent])
        zd2 = dense_codes(sae, pert[rows, d2])
        spec = real.clone()
        spec[rows, parent] = False
        jet_of = rows[:, None].expand_as(spec)[spec]
        zs_c = dense_codes(sae, clean[spec])
        zs_p = dense_codes(sae, pert[spec])
        L = zp.shape[1]
        sdz = torch.zeros(b, L, device=clean.device).index_add_(0, jet_of, (zs_p - zs_c).abs())
        sz = torch.zeros(b, L, device=clean.device).index_add_(0, jet_of, zs_c)
        J = ((zp > 0) | (zd1 > 0) | (zd2 > 0)).double()
        s = self.s
        s["n_parent"] += (zp > 0).double().sum(0)
        s["n_J"] += J.sum(0)
        s["sum_zp"] += (J * zp).sum(0)
        s["sum_add"] += (J * (zd1 + zd2 - zp).abs()).sum(0)
        s["sum_copy"] += (J * 0.5 * ((zd1 - zp).abs() + (zd2 - zp).abs())).sum(0)
        s["sum_spec_dz"] += (J * sdz).sum(0)
        s["sum_spec_z"] += (J * sz).sum(0)
        s["n_fire_tok"] += (zp > 0).double().sum(0) + (zs_c > 0).double().sum(0)
        self.n_tok += int(real.sum())

    def numpy(self):
        return {k: v.cpu().numpy() for k, v in self.s.items()} | {"n_tok": self.n_tok}


def ratios(s):
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.where(s["sum_zp"] > 0, s["sum_add"] / s["sum_zp"], np.inf)
        C = np.where(s["sum_zp"] > 0, s["sum_copy"] / s["sum_zp"], np.inf)
        # 0 / 0: the latent is silent on the spectators of its jets and stays silent
        S = np.where(s["sum_spec_z"] > 0, s["sum_spec_dz"] / s["sum_spec_z"],
                     np.where(s["sum_spec_dz"] > 0, np.inf, 0.0))
    return A, C, S


def classify(A, C, S, n_parent, thr=THRESHOLD, min_jets=MIN_PARENT_JETS):
    cls = np.where((A <= thr) & (S <= thr), "additive", np.where((C <= thr) & (S <= thr), "copying", "neither"))
    return np.where(n_parent >= min_jets, cls, "unclassified")


def fisher(a, b, c, d):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, b], [c, d]])[1])


def read_criteria(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(r["latent"]): (r["best_observable"], float(r["best_spearman"])) for r in rows}


def rules(out, criteria_dir):
    meta = json.loads((out / "meta.json").read_text())
    res, lat_rows, pop = dict(meta=meta, configs={}), [], []
    p1, p2 = {}, {}
    for L, k in CONFIGS:
        cfg = f"L{L}_k{k}"
        crit = read_criteria(Path(criteria_dir) / f"{HOOK}_L{L}_k{k}.csv")
        per = {}
        for v in VARIANTS:
            s = dict(np.load(out / "raw" / f"{v}_{cfg}.npz"))
            freq = s["n_fire_tok"] / s["n_tok"]
            elig = np.sort(list(crit)) if v == "kin" else np.flatnonzero(freq >= MIN_FREQ)
            A, C, S = ratios(s)
            cls = classify(A, C, S, s["n_parent"])
            c = {name: int((cls[elig] == name).sum()) for name in ("additive", "copying", "neither", "unclassified")}
            c.update(eligible=int(len(elig)), classified=int(len(elig) - c["unclassified"]))
            c["frac_additive"] = c["additive"] / c["classified"] if c["classified"] else float("nan")
            c["frac_copying"] = c["copying"] / c["classified"] if c["classified"] else float("nan")
            c["median_A"] = float(np.median(A[elig][cls[elig] != "unclassified"])) if c["classified"] else None
            c["median_C"] = float(np.median(C[elig][cls[elig] != "unclassified"])) if c["classified"] else None
            c["median_S"] = float(np.median(S[elig][cls[elig] != "unclassified"])) if c["classified"] else None
            per[v] = dict(counts=c, cls=cls, elig=elig, A=A, C=C, S=S, n_parent=s["n_parent"], n_J=s["n_J"])
            pop.append(dict(config=cfg, variant=v, **c))
            if v == "kin":
                for i in elig:
                    obs, rho = crit[int(i)]
                    lat_rows.append(dict(config=cfg, latent=int(i), best_observable=obs, best_spearman=rho,
                                         aligned=rho >= 0.3, n_parent_jets=int(s["n_parent"][i]), n_J=int(s["n_J"][i]),
                                         A=A[i], C=C[i], S=S[i], cls=cls[i]))
        kc = per["kin"]["counts"]
        r1 = {}
        for ctl in ("kin_random", "kin_shuffled"):
            cc = per[ctl]["counts"]
            r1[ctl] = dict(p=fisher(kc["additive"], kc["classified"] - kc["additive"],
                                    cc["additive"], cc["classified"] - cc["additive"]),
                           diff=kc["frac_additive"] - cc["frac_additive"])
        p1[cfg] = max(r1["kin_random"]["p"], r1["kin_shuffled"]["p"])
        # rule 2
        kin = per["kin"]
        al = [int(i) for i in kin["elig"] if crit[int(i)][1] >= 0.3 and kin["cls"][i] != "unclassified"]
        safe = np.array([crit[i][0] in SAFE for i in al], dtype=bool)
        add = np.array([kin["cls"][i] == "additive" for i in al], dtype=bool)
        tab = [[int((safe & add).sum()), int((safe & ~add).sum())], [int((~safe & add).sum()), int((~safe & ~add).sum())]]
        p2[cfg] = fisher(tab[0][0], tab[0][1], tab[1][0], tab[1][1]) if al else 1.0
        examples = sorted((i for i in kin["elig"] if kin["cls"][i] == "additive"), key=lambda i: -crit[int(i)][1])[:10]
        res["configs"][cfg] = dict(
            counts={v: per[v]["counts"] for v in VARIANTS}, rule1=r1,
            rule2=dict(n_aligned_classified=len(al), table_safe_vs_additive=tab, p=p2[cfg]),
            additive_examples=[dict(latent=int(i), best_observable=crit[int(i)][0], best_spearman=crit[int(i)][1],
                                    A=float(kin["A"][i]), C=float(kin["C"][i]), S=float(kin["S"][i]),
                                    n_parent_jets=int(kin["n_parent"][i])) for i in examples])
    rej1, rej2 = groups.bh(p1, q=0.05), groups.bh(p2, q=0.05)
    for cfg, r in res["configs"].items():
        both = all(r["rule1"][c]["p"] <= 0.05 for c in ("kin_random", "kin_shuffled"))
        r["rule1"]["claimed"] = bool(both and cfg in rej1)
        r["rule1"]["same_sign_vs_both"] = bool(np.sign(r["rule1"]["kin_random"]["diff"]) ==
                                               np.sign(r["rule1"]["kin_shuffled"]["diff"]))
        r["rule2"]["claimed"] = cfg in rej2
    (out / "rules.json").write_text(json.dumps(res, indent=1, default=float))
    for name, rows in (("population.csv", pop), ("latents_kin.csv", lat_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for cfg, r in res["configs"].items():
        print(f"\n== {cfg}")
        for v in VARIANTS:
            c = r["counts"][v]
            print(f"  {v:13s} eligible {c['eligible']:5d} classified {c['classified']:5d}: additive {c['additive']:4d} "
                  f"({c['frac_additive']:.3f}) copying {c['copying']:4d} neither {c['neither']:4d} | median A "
                  f"{c['median_A']} C {c['median_C']} S {c['median_S']}")
        print(f"  rule 1: vs random p {r['rule1']['kin_random']['p']:.3g} (diff {r['rule1']['kin_random']['diff']:+.3f}), "
              f"vs shuffled p {r['rule1']['kin_shuffled']['p']:.3g} (diff {r['rule1']['kin_shuffled']['diff']:+.3f}) "
              f"-> claimed {r['rule1']['claimed']}")
        print(f"  rule 2: {r['rule2']['n_aligned_classified']} aligned classified, table [[safe&add, safe&not], "
              f"[unsafe&add, unsafe&not]] {r['rule2']['table_safe_vs_additive']}, p {r['rule2']['p']:.3g} "
              f"-> claimed {r['rule2']['claimed']}")
        print("  additive examples:", [(e["latent"], e["best_observable"], round(e["best_spearman"], 3))
                                       for e in r["additive_examples"][:6]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--criteria", default="runs/criteria")
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    if args.rules_only:
        return rules(out, args.criteria)
    t0 = time.time()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    dev = args.device
    root = Path(__file__).resolve().parent.parent
    models = {"kin": load_part("kin", root / "models", dev),
              "kin_random": load_part("kin", root / "models", dev, random_init_seed=0)}
    saes = {(v, L, k): load_sae(Path(args.saes) / f"{v}_{HOOK}_L{L}_k{k}_s0.pt", dev)
            for v in VARIANTS for L, k in CONFIGS}
    acc = {key: Accumulator(sae.enc.out_features, dev) for key, sae in saes.items()}
    n_jets, n_excluded, checks = 0, 0, {}
    for fi, f in enumerate(sorted(args.files)):
        d = read_jetclass(f, max_jets=args.eval_jets, first_jet=args.eval_first, extra=False)
        p4s, ms, ok, parent, d2 = split_jets(d["p4"], d["mask"])
        n_excluded += int((~ok).sum())
        sel = np.flatnonzero(ok)
        p4, mask, p4s, ms, parent, d2 = d["p4"][sel], d["mask"][sel], p4s[sel], ms[sel], parent[sel], d2[sel]
        if fi == 0:
            checks = feature_check(p4[:50], mask[:50], p4s[:50], ms[:50], parent[:50], d2[:50])
            print("input check on 50 jets (max |diff|; daughters' log pT, log E terms shifted by log 2):",
                  {k: f"{v:.2g}" for k, v in checks.items()}, flush=True)
        fc, vc, mc = inputs.build_inputs(p4, mask, "kin")
        fp, vp, mp = inputs.build_inputs(p4s, ms, "kin")
        for s in range(0, len(sel), args.batch_size):
            e = min(s + args.batch_size, len(sel))
            P = int(mp[s:e, 0].sum(1).max())
            tc = [torch.from_numpy(a[s:e, ..., :P]).to(dev) for a in (fc, vc, mc)]
            tp = [torch.from_numpy(a[s:e, ..., :P]).to(dev) for a in (fp, vp, mp)]
            real = tc[2][:, 0] > 0
            par = torch.from_numpy(parent[s:e]).to(dev)
            dd = torch.from_numpy(d2[s:e]).to(dev)
            for mname, model in models.items():
                toks = []
                for x, v, m in (tc, tp):
                    with torch.no_grad(), ActivationRecorder(model, [HOOK]) as rec:
                        model(x, v=v, mask=m)
                    toks.append(rec.acts[HOOK].transpose(0, 1).float())
                for (var, L, k), sae in saes.items():
                    if (var == "kin_random") == (mname == "kin_random"):
                        acc[(var, L, k)].add(sae, toks[0], toks[1], real, par, dd)
        n_jets += len(sel)
        print(f"{Path(f).name}: {len(sel)} jets ({(~ok).sum()} at the particle limit) ({time.time() - t0:.0f} s)",
              flush=True)
    for (v, L, k), a in acc.items():
        np.savez(out / "raw" / f"{v}_L{L}_k{k}.npz", **a.numpy())
    (out / "meta.json").write_text(json.dumps(dict(n_jets=n_jets, n_excluded=n_excluded, input_check=checks,
                                                   args=vars(args), seconds=time.time() - t0), indent=1))
    print(f"forward passes done: {n_jets} jets, {n_excluded} excluded ({time.time() - t0:.0f} s)", flush=True)
    rules(out, args.criteria)


if __name__ == "__main__":
    main()
