#!/usr/bin/env python3
"""WP3 readout weight of pooled `cls_blocks.1` SAE latents: how strongly each decoder direction reaches the logits.

`cls_blocks.1` feeds the classifier only through the final LayerNorm `norm`
and the linear head `fc`; most `norm` channels have ~zero gain (PLAN.md), so
many residual directions are invisible to the classifier. Per latent of each
SAE, on its held-out jets:
  gain      |G d| / median sigma, G = W_fc diag(gamma) (I - 11^T / C), d the unit
            decoder direction, sigma the LayerNorm denominator over jets
            (the linearised readout at a typical jet, ignoring the x x^T term);
  rel_gain  gain over the median gain of 10,000 random unit directions;
  live_share  fraction of |d|^2 on the channels with |gamma| > 1e-2;
  ablation  exact mean |Delta logit| (mean over classes and firing jets) when the
            latent's decoded contribution is removed before `norm`, and the
            fraction of firing jets whose predicted class changes.
A latent is flagged negligible if rel_gain < 0.1 (DECISIONS.md, 2026-10-29).

Example:
    python3 scripts/readout.py runs/sae/kin_cls_blocks.1_*.pt --device cuda -o runs/readout
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from criteria import load_sae, sparse_codes  # noqa: E402

NEGLIGIBLE = 0.1
LIVE_GAIN = 1e-2
LN_EPS = 1e-5


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("saes", nargs="+")
    ap.add_argument("--weights", default="models/ParT_kin.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    dev, t0 = args.device, time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True)
    gamma, beta = sd["mod.norm.weight"].double().to(dev), sd["mod.norm.bias"].double().to(dev)
    W, b = sd["mod.fc.0.weight"].double().to(dev), sd["mod.fc.0.bias"].double().to(dev)
    C = len(gamma)
    G = W * gamma[None] @ (torch.eye(C, dtype=torch.float64, device=dev) - 1 / C)
    live = gamma.abs() > LIVE_GAIN

    def head(x):
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        return ((x - mu) / torch.sqrt(var + LN_EPS) * gamma + beta) @ W.T + b

    acts_cache, summary = {}, []
    for path in sorted(args.saes):
        sae, ck = load_sae(path, dev)
        if ck["hook"] != "cls_blocks.1":
            continue
        key = tuple(ck["sources"])
        if key not in acts_cache:
            acts_cache = {key: np.concatenate([np.load(f)["act/cls_blocks.1"] for f in ck["sources"]])}
        held = acts_cache[key][~ck["is_train"]].astype(np.float32)
        xh = torch.from_numpy(held).to(dev).double()
        sigma = torch.sqrt(xh.var(1, unbiased=False) + LN_EPS)
        s_med = float(sigma.median())
        d = sae.dec.weight.detach().double()
        d = d / d.norm(dim=0, keepdim=True)
        gain = ((G @ d).norm(dim=0) / s_med).cpu().numpy()
        u = torch.randn(C, 10000, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(dev)
        ref = float(((G @ (u / u.norm(dim=0, keepdim=True))).norm(dim=0) / s_med).median())
        live_share = (d[live] ** 2).sum(0).cpu().numpy()

        idx, val = sparse_codes(sae, held, dev)
        L, k, scale = ck["n_latents"], ck["k"], float(ck["norm_scale"])
        sum_d, n_fire, flips, act = (torch.zeros(L, dtype=torch.float64, device=dev) for _ in range(4))
        for a in range(0, len(held), 8192):
            x = xh[a:a + 8192]
            ii, vv = idx[a:a + 8192].to(dev).long(), val[a:a + 8192].to(dev).double()
            clean = head(x)
            xa = x[:, None, :] - scale * vv[..., None] * d.T[ii]  # (B, k, C)
            abl = head(xa)
            on = vv > 0
            dl = (abl - clean[:, None]).abs().mean(-1)
            sum_d.index_add_(0, ii[on], dl[on])
            n_fire.index_add_(0, ii[on], torch.ones_like(dl[on]))
            flips.index_add_(0, ii[on], (abl.argmax(-1) != clean.argmax(-1)[:, None])[on].double())
            act.index_add_(0, ii[on], scale * vv[on])
        n_fire = n_fire.cpu().numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_dl, flip, mean_act = (t.cpu().numpy() / n_fire for t in (sum_d, flips, act))
        rel = gain / ref
        rows = [dict(sae=Path(path).name, latents=L, k=k, seed=ck["seed"], latent=i, heldout_jets_firing=int(n_fire[i]),
                     rel_gain=float(rel[i]), gain=float(gain[i]), live_share=float(live_share[i]),
                     mean_abs_dlogit=float(mean_dl[i]), flip_fraction=float(flip[i]), mean_activation=float(mean_act[i]),
                     negligible=bool(rel[i] < NEGLIGIBLE)) for i in range(L) if n_fire[i] > 0]
        with open(out_dir / f"{Path(path).stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        r = np.array([x["rel_gain"] for x in rows])
        dl = np.array([x["mean_abs_dlogit"] for x in rows])
        ls = np.array([x["live_share"] for x in rows])
        summary.append(dict(sae=Path(path).stem, live=len(rows), negligible=int((r < NEGLIGIBLE).sum()),
                            negligible_frac=float((r < NEGLIGIBLE).mean()), median_rel_gain=float(np.median(r)),
                            p10_rel_gain=float(np.percentile(r, 10)), p90_rel_gain=float(np.percentile(r, 90)),
                            median_live_share=float(np.median(ls)), median_dlogit=float(np.median(dl)),
                            median_dlogit_negligible=float(np.median(dl[r < NEGLIGIBLE])) if (r < NEGLIGIBLE).any()
                            else float("nan"),
                            spearman_gain_vs_dlogit_per_act=float(spearmanr(r, dl / np.array(
                                [x["mean_activation"] for x in rows])).statistic),
                            random_direction_gain=ref, sigma_median=s_med))
        print(f"{Path(path).name}: {summary[-1]} ({time.time() - t0:.0f} s)", flush=True)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    keys = ["sae", "live", "negligible", "negligible_frac", "median_rel_gain", "p10_rel_gain", "p90_rel_gain",
            "median_live_share", "median_dlogit", "median_dlogit_negligible", "spearman_gain_vs_dlogit_per_act"]
    print("\n| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for s in summary:
        print("| " + " | ".join(f"{s[c]:.3g}" if isinstance(s[c], float) else str(s[c]) for c in keys) + " |")


if __name__ == "__main__":
    main()
