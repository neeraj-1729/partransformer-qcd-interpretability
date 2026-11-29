#!/usr/bin/env python3
"""Population-level test (DECISIONS.md, 2026-10-30): do kin latents pass (a), (b), (c) nominally more often than control latents?

For one hook, from the criteria_fdr.py outputs of the three variants (kin and
the two controls, seed-0 eligible latents): the fraction passing
  (a) p_a <= 0.05;
  (b) p_b <= 0.05 under the kin rule for every variant: beat both the other
      control and the variant's own other seeds (for kin, p_b as in the run);
  (c) a live partner at decoder |cos| > 0.9 in seed 1 or 2 of the same
      variant and config (the per-latent part of (c));
and for kin vs each control the difference in proportions with its Newcombe
hybrid-score 95% CI and the two-sided Fisher exact p, pooled over configs and
per config.

Example:
    python3 scripts/population.py --hook blocks.7 --fdr runs/criteria_fdr_hr -o runs/population
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from criteria import partner_cos  # noqa: E402
from criteria_fdr import ALPHA, B_CONTROLS  # noqa: E402

VARIANTS = ["kin", "kin_shuffled", "kin_random"]
Z = 1.959963984540054


def wilson(x, n):
    """Wilson score 95% interval of a binomial proportion."""
    p = x / n
    c = (p + Z ** 2 / (2 * n)) / (1 + Z ** 2 / n)
    h = Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) / (1 + Z ** 2 / n)
    return c - h, c + h


def newcombe(x1, n1, x2, n2):
    """Difference p1 - p2 and its Newcombe (1998, method 10) hybrid-score 95% CI."""
    p1, p2 = x1 / n1, x2 / n2
    (l1, u1), (l2, u2) = wilson(x1, n1), wilson(x2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def passes(rows, v, saes, hook):
    """Per latent: (config, pass (a), pass (b) under the kin rule, pass (c) per latent)."""
    c1, c2 = B_CONTROLS[v]
    f = lambda r, c: float(r[c])  # noqa: E731
    out, decs = [], {}
    for r in rows:
        L, k = int(r["latents"]), int(r["k"])
        if (L, k) not in decs:
            d = {}
            for s in (0, 1, 2):
                ck = torch.load(Path(saes, f"{v}_{hook}_L{L}_k{k}_s{s}.pt"), map_location="cpu", weights_only=False)
                d[s] = ck["state_dict"]["dec.weight"].numpy(), np.asarray(ck["heldout_freq"]) > 0
            decs[(L, k)] = np.maximum(partner_cos(d[0][0], d[1][0], d[1][1]), partner_cos(d[0][0], d[2][0], d[2][1]))
        p_s = max(f(r, f"p_spear_{c1}"), f(r, f"p_spear_{c2}"))
        p_r = max(f(r, f"p_r2_{c1}"), f(r, f"p_r2_{c2}"))
        out.append(((L, k), f(r, "p_a") <= ALPHA, min(1, 2 * min(p_s, p_r)) <= ALPHA,
                    bool(decs[(L, k)][int(r["latent"])] > 0.9)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", required=True)
    ap.add_argument("--fdr", default="runs/criteria_fdr_hr", help="criteria_fdr.py output directory")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, help="kin first, then the controls to compare with")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    variants = args.variants
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {v: passes(list(csv.DictReader(open(Path(args.fdr, f"{v}_{args.hook}.csv")))), v, args.saes, args.hook)
           for v in variants}
    configs = sorted({c for c, *_ in res["kin"]})
    rows = []
    for j, crit in enumerate(["a", "b", "c"], start=1):
        for cfg in ["all"] + configs:
            sel = {v: [x[j] for x in res[v] if cfg == "all" or x[0] == cfg] for v in variants}
            n1, x1 = len(sel["kin"]), int(sum(sel["kin"]))
            for c in variants[1:]:
                n2, x2 = len(sel[c]), int(sum(sel[c]))
                d, lo, hi = newcombe(x1, n1, x2, n2)
                p = fisher_exact([[x1, n1 - x1], [x2, n2 - x2]]).pvalue
                rows.append(dict(hook=args.hook, criterion=crit, config=cfg if cfg == "all" else f"L{cfg[0]} k{cfg[1]}",
                                 control=c, kin_pass=x1, kin_n=n1, kin_rate=x1 / n1, control_pass=x2, control_n=n2,
                                 control_rate=x2 / n2, diff=d, ci_lo=lo, ci_hi=hi, fisher_p=p))
    with open(out_dir / f"population_{args.hook}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])[1:]
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in keys) + " |")


if __name__ == "__main__":
    main()
