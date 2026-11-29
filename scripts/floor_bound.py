#!/usr/bin/env python3
"""Best case at infinite Monte Carlo resolution: BH counts with every p-value at its floor set to 0 (diagnostic, not a result).

Floors per latent: (a) max(1 / (n_null_max + 1), 1 / (m_ii + 1)); (b) 2 / (min over the two controls of m_b + 1),
the smallest p_b the matched pools allow. Example:
    python3 scripts/floor_bound.py runs/criteria_fdr_hr/kin_blocks.7.csv runs/criteria_fdr_1m/kin_blocks.7.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from criteria_fdr import bh  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="+", help="criteria_fdr.py outputs of the kin latents")
    ap.add_argument("--n-null-max", type=int, default=4999)
    args = ap.parse_args()
    print("| file | n | p_a at floor | p_b at floor | BH(a) | BH(b) | BH(a), floors 0 | BH(b), floors 0 | "
          "all three, floors 0 |\n|---|---|---|---|---|---|---|---|---|")
    for f in args.csv:
        rows = list(csv.DictReader(open(f)))
        g = lambda c: np.array([float(r[c]) for r in rows])  # noqa: E731
        pa, pb, mii = g("p_a"), g("p_b"), g("m_ii")
        mb = np.minimum(g("m_b_kin_random"), g("m_b_kin_shuffled"))
        fa = pa <= np.maximum(1 / (args.n_null_max + 1), 1 / (mii + 1)) * (1 + 1e-9)
        fb = pb <= 2 / (mb + 1) * (1 + 1e-9)
        c = np.array([r["pass_c"] == "True" for r in rows])
        a0, b0 = bh(np.where(fa, 0, pa)), bh(np.where(fb, 0, pb))
        print(f"| {f} | {len(rows)} | {fa.sum()} | {fb.sum()} | {bh(pa).sum()} | {bh(pb).sum()} | {a0.sum()} | "
              f"{b0.sum()} | {(a0 & b0 & c).sum()} |")


if __name__ == "__main__":
    main()
