#!/usr/bin/env python3
"""Which of (a), (b), (c) removes the most latents at one hook? Pass/fail of each criterion per latent, real vs controls.

From the criteria_fdr.py outputs of kin, kin_random and kin_shuffled (seed-0
eligible latents of every config, full families): per latent, pass/fail of
  (a) p_a, (b) p_b under the kin rule for every variant (as population.py),
  each after BH at q = 0.05 over the variant's family and nominally (<= 0.05);
  (c) per-latent replication: a live partner at decoder |cos| > 0.9 in seed 1
      or 2 of the same variant and config (for kin also with the config-level
      gate, i.e. pass_c of criteria.py);
the 2x2x2 table of counts per variant, the latents each criterion removes among
those passing the other two, and for latents passing (a) and (b) the
distribution of the partner |cos| and of the number of seeds (of 1, 2) that
replicate them, against all latents and against the controls.

Example:
    python3 scripts/binding.py --hook blocks.7 --fdr runs/criteria_fdr_hr -o runs/binding
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from criteria import partner_cos  # noqa: E402
from criteria_fdr import ALPHA, B_CONTROLS, bh  # noqa: E402

VARIANTS = ["kin", "kin_random", "kin_shuffled"]


def load(fdr, saes, v, hook):
    """Per latent of variant v: config, p_a, kin-rule p_b, partner |cos| in seeds 1 and 2, kin pass_c."""
    rows = list(csv.DictReader(open(Path(fdr, f"{v}_{hook}.csv"))))
    c1, c2 = B_CONTROLS[v]
    f = lambda r, c: float(r[c])  # noqa: E731
    cos, out = {}, []
    for r in rows:
        L, k = int(r["latents"]), int(r["k"])
        if (L, k) not in cos:
            d = {}
            for s in (0, 1, 2):
                ck = torch.load(Path(saes, f"{v}_{hook}_L{L}_k{k}_s{s}.pt"), map_location="cpu", weights_only=False)
                d[s] = ck["state_dict"]["dec.weight"].numpy(), np.asarray(ck["heldout_freq"]) > 0
            cos[(L, k)] = [partner_cos(d[0][0], d[s][0], d[s][1]) for s in (1, 2)]
        i = int(r["latent"])
        p_b = min(1, 2 * min(max(f(r, f"p_spear_{c1}"), f(r, f"p_spear_{c2}")),
                             max(f(r, f"p_r2_{c1}"), f(r, f"p_r2_{c2}"))))
        out.append(dict(config=f"L{L} k{k}", latent=i, p_a=f(r, "p_a"), p_b=p_b, cos1=float(cos[(L, k)][0][i]),
                        cos2=float(cos[(L, k)][1][i]), pass_c_kin=r.get("pass_c") == "True"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", required=True)
    ap.add_argument("--fdr", default="runs/criteria_fdr_hr")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags, data = {}, {}
    for v in args.variants:
        d = load(args.fdr, args.saes, v, args.hook)
        data[v] = d
        pa, pb = np.array([x["p_a"] for x in d]), np.array([x["p_b"] for x in d])
        cmax = np.maximum([x["cos1"] for x in d], [x["cos2"] for x in d])
        c = cmax > 0.9
        flags[(v, "fdr")] = (bh(pa), bh(pb), c)
        flags[(v, "nominal")] = (pa <= ALPHA, pb <= ALPHA, c)
        if v == "kin":
            gate = np.array([x["pass_c_kin"] for x in d])
            flags[("kin (c with gate)", "fdr")] = (bh(pa), bh(pb), gate)
            flags[("kin (c with gate)", "nominal")] = (pa <= ALPHA, pb <= ALPHA, gate)
    cols = list(dict.fromkeys(v for v, _ in flags))
    rows = []
    for mode in ("fdr", "nominal"):
        print(f"\n2x2x2 counts, {args.hook}, (a), (b) {'after BH (q = 0.05)' if mode == 'fdr' else 'nominal (p <= 0.05)'}, "
              "(c) per-latent replication:\n| (a) | (b) | (c) | " + " | ".join(cols) + " |\n|" + "---|" * (3 + len(cols)))
        for a, b, c in itertools.product((True, False), repeat=3):
            cnt = {v: int(((fa == a) & (fb == b) & (fc == c)).sum()) for v in cols
                   for fa, fb, fc in [flags[(v, mode)]]}
            rows.append(dict(hook=args.hook, mode=mode, a=a, b=b, c=c, **cnt))
            print(f"| {'pass' if a else 'fail'} | {'pass' if b else 'fail'} | {'pass' if c else 'fail'} | "
                  + " | ".join(str(cnt[v]) for v in cols) + " |")
        print(f"\nRemoved by each criterion among latents passing the other two ({mode}): "
              "count removed / passing the other two (fraction removed)\n| variant | (a) | (b) | (c) |\n|---|---|---|---|")
        for v in cols:
            fa, fb, fc = flags[(v, mode)]
            cells = []
            for this, o1, o2 in ((fa, fb, fc), (fb, fa, fc), (fc, fa, fb)):
                n = int((o1 & o2).sum())
                cells.append(f"{int((o1 & o2 & ~this).sum())} / {n}" + (f" ({(o1 & o2 & ~this).sum() / n:.0%})" if n else ""))
            print(f"| {v} | " + " | ".join(cells) + " |")
    with open(out_dir / f"binding_{args.hook}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nReplication of latents passing (a) and (b) nominally vs all eligible latents, per variant: n, "
          "seeds of {1, 2} with a partner at |cos| > 0.9 (0 / 1 / 2), partner |cos| (max over seeds 1, 2) quartiles, "
          "fraction > 0.7 / 0.8 / 0.9\n| variant | set | n | 0 / 1 / 2 seeds | |cos| 25/50/75% | > 0.7 | > 0.8 | > 0.9 |"
          "\n|---|---|---|---|---|---|---|---|")
    rep = []
    for v in args.variants:
        d = data[v]
        fa, fb, _ = flags[(v, "nominal")]
        c1, c2 = np.array([x["cos1"] for x in d]), np.array([x["cos2"] for x in d])
        nseeds, cmax = (c1 > 0.9).astype(int) + (c2 > 0.9), np.maximum(c1, c2)
        for name, sel in (("(a) & (b)", fa & fb), ("all", np.ones(len(d), bool))):
            n = int(sel.sum())
            if not n:
                print(f"| {v} | {name} | 0 | | | | | |")
                continue
            q = np.percentile(cmax[sel], [25, 50, 75])
            r = dict(variant=v, set=name, n=n, **{f"seeds_{j}": int((nseeds[sel] == j).sum()) for j in (0, 1, 2)},
                     cos_q25=q[0], cos_q50=q[1], cos_q75=q[2],
                     **{f"frac_gt_{t}": float((cmax[sel] > t).mean()) for t in (0.7, 0.8, 0.9)})
            rep.append(r)
            print(f"| {v} | {name} | {n} | {r['seeds_0']} / {r['seeds_1']} / {r['seeds_2']} | "
                  f"{q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} | {r['frac_gt_0.7']:.1%} | {r['frac_gt_0.8']:.1%} | "
                  f"{r['frac_gt_0.9']:.1%} |")
        if v == "kin":
            print("| kin (a) & (b), per config: " + ", ".join(
                f"{cfg} {int((fa & fb & (np.array([x['config'] for x in d]) == cfg)).sum())} latents, "
                f"{(cmax[fa & fb & (np.array([x['config'] for x in d]) == cfg)] > 0.9).mean():.0%} replicate"
                for cfg in dict.fromkeys(x["config"] for x in d)) + " |||||||")
    with open(out_dir / f"replication_{args.hook}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep[0]))
        w.writeheader()
        w.writerows(rep)


if __name__ == "__main__":
    main()
