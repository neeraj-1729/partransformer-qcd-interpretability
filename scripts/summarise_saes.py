#!/usr/bin/env python3
"""Summarise a set of trained SAEs: held-out FVU, dead latents, seed replication.

Groups checkpoints named {variant}_{hook}_L{latents}_k{k}_s{seed}.pt by
everything except the seed, prints one markdown row per group (mean and spread
over seeds) and writes one CSV row per checkpoint.

Seed replication: for each pair of seeds, the fraction of live latents of the
first whose decoder direction has cosine > 0.9 with some live latent of the
second (PLAN.md, WP2).

Example:
    python3 scripts/summarise_saes.py runs/sae/*.pt -o runs/sae/summary.csv
"""
import argparse
import csv
import itertools
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

NAME = re.compile(r"(?P<prefix>.+)_L(?P<latents>\d+)_k(?P<k>\d+)_s(?P<seed>\d+)\.pt$")


def replication(dec_a, dec_b, live_a, live_b, threshold=0.9):
    """Fraction of live latents in a with a live partner in b at cosine > threshold."""
    a = dec_a[:, live_a] / np.linalg.norm(dec_a[:, live_a], axis=0)
    b = dec_b[:, live_b] / np.linalg.norm(dec_b[:, live_b], axis=0)
    return float((np.abs(a.T @ b).max(1) > threshold).mean()) if a.shape[1] and b.shape[1] else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    rows, groups = [], defaultdict(dict)
    for path in sorted(args.checkpoints):
        m = NAME.search(Path(path).name)
        if m is None:
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        # Hook labels contain underscores (cls_blocks.1); the variant is the activations' directory.
        variant = Path(ck["sources"][0]).parent.name + ("_shuffled" if ck.get("shuffle_dims") is not None else "")
        if not m["prefix"].startswith(variant + "_"):
            raise ValueError(f"{path}: name does not start with variant {variant}")
        hook = m["prefix"][len(variant) + 1:]
        freq = np.asarray(ck["heldout_freq"])
        row = dict(file=Path(path).name, variant=variant, hook=hook, latents=int(m["latents"]),
                   k=int(m["k"]), seed=int(m["seed"]), d_in=ck["d_in"], heldout_fvu=ck["heldout_fvu"],
                   heldout_dead=float((freq == 0).mean()), rare_lt_1e4=float((freq < 1e-4).mean()))
        rows.append(row)
        groups[(row["variant"], row["hook"], row["latents"], row["k"])][row["seed"]] = (
            ck["state_dict"]["dec.weight"].numpy(), freq > 0)

    print("| variant | hook | d_in | latents | k | seeds | held-out FVU | dead (held-out) | seed replication |")
    print("|---|---|---|---|---|---|---|---|---|")
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["variant"], r["hook"], r["latents"], r["k"])].append(r)
    for key in sorted(by_key, key=lambda t: (t[1], t[0], t[2], t[3])):
        rs = by_key[key]
        fvu = np.array([r["heldout_fvu"] for r in rs])
        dead = np.array([r["heldout_dead"] for r in rs])
        seeds = groups[key]
        rep = [replication(seeds[a][0], seeds[b][0], seeds[a][1], seeds[b][1])
               for a, b in itertools.permutations(sorted(seeds), 2)]
        spread = lambda x, f: f.format(x.mean()) + (f" ± {f}".format(x.std(ddof=1)) if len(x) > 1 else "")  # noqa: E731
        rep_s = f"{np.mean(rep):.1%} ({min(rep):.1%}–{max(rep):.1%})" if rep else "n/a (1 seed)"
        print(f"| {key[0]} | {key[1]} | {rs[0]['d_in']} | {key[2]} | {key[3]} | {len(rs)} | "
              f"{spread(fvu, '{:.4f}')} | {spread(dead * 100, '{:.1f}')}% | {rep_s} |")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} checkpoints -> {args.output}")


if __name__ == "__main__":
    main()
