#!/usr/bin/env python3
"""Group labels of kin SAEs of any seed: the alignment part of criterion (b) only (WP3e, PLAN.md section 5).

For each config and seed, the kin SAE `kin_{hook}_L{L}_k{k}_s{seed}.pt` is scored on the
held-out tokens of the 200k sweep with `criteria.load_heldout` and `criteria.alignment_scores`
(the code path that wrote runs/criteria): held-out frequency, best |Spearman| over the 12
per-particle and 11 jet observables, the best observable, and the EFP ridge R^2 (written
but not used for groups). Nothing else of the criterion is computed. One CSV per config and
seed, one row per eligible latent (held-out frequency >= 1e-4), with the runs/criteria columns
that `group_ablation.read_labels` reads.

With --check-dir, seed 0 is compared with the existing criteria CSVs: same eligible latents,
same best observables, and best |Spearman|, frequency and R^2 compared value by value.
The script exits with status 2 if seed 0 does not reproduce the labels exactly.

Example:
    python3 scripts/seed_labels.py --seeds 0 1 2 --check-dir runs/criteria --device cuda \
        -o runs/group_ablation_seeds/labels
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import criteria  # noqa: E402

FIELDS = ["hook", "latents", "k", "seed", "latent", "freq", "best_spearman", "best_observable", "r2_efp"]


def label_rows(hook, L, k, seed, scores):
    elig = scores["eligible"]
    return [dict(hook=hook, latents=L, k=k, seed=seed, latent=int(i), freq=float(scores["freq"][i]),
                 best_spearman=float(scores["spear"][i]), best_observable=scores["best_obs"][i],
                 r2_efp=float(scores["r2"][i])) for i in np.flatnonzero(elig)]


def compare(rows, ref_path):
    """Seed-0 rows against a criteria CSV: dict of checks; 'exact' is True only if everything is identical."""
    with open(ref_path, newline="") as f:
        ref = list(csv.DictReader(f))
    out = dict(n_new=len(rows), n_ref=len(ref))
    a = {r["latent"]: r for r in rows}
    b = {int(r["latent"]): r for r in ref}
    out["same_latents"] = set(a) == set(b)
    common = sorted(set(a) & set(b))
    out["observable_mismatch"] = [i for i in common if a[i]["best_observable"] != b[i]["best_observable"]]
    for col in ("freq", "best_spearman", "r2_efp"):
        d = np.array([abs(a[i][col] - float(b[i][col])) for i in common])
        out[f"max_abs_diff_{col}"] = float(d.max()) if len(d) else 0.0
        # repr round trip: criteria.py wrote float(x) with csv, i.e. repr, so equal floats give equal strings
        out[f"n_string_diff_{col}"] = int(sum(repr(a[i][col]) != b[i][col] for i in common))
    group_new = {i for i in common if a[i]["best_spearman"] >= 0.3}
    group_ref = {i for i in common if float(b[i]["best_spearman"]) >= 0.3}
    out["aligned_membership_diff"] = sorted(group_new ^ group_ref)
    out["exact"] = bool(out["same_latents"] and not out["observable_mismatch"]
                        and all(out[f"n_string_diff_{c}"] == 0 for c in ("freq", "best_spearman")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", default="blocks.7")
    ap.add_argument("--configs", nargs="+", default=["1024:8", "4096:16", "4096:32"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tokens", default="runs/tokens")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--wp1", default="runs/kin")
    ap.add_argument("--check-dir", default=None, help="criteria CSVs to compare seed 0 with")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    H = criteria.load_heldout(Path(args.tokens), Path(args.saes), Path(args.wp1), args.hook)
    print(f"{args.hook}: {H['n_tok']} held-out tokens in {H['n_jets']} held-out jets; {len(H['tok_names'])} "
          f"per-particle and {len(H['jet_obs_names'])} jet observables, {H['log_efp'].shape[1]} EFPs "
          f"({time.time() - t0:.0f} s)", flush=True)
    checks = {}
    for config in args.configs:
        L, k = map(int, config.split(":"))
        for seed in args.seeds:
            path = Path(args.saes) / f"kin_{args.hook}_L{L}_k{k}_s{seed}.pt"
            sae, ck = criteria.load_sae(path, args.device)
            if not np.array_equal(ck["is_train"], criteria.torch.load(
                    next(Path(args.saes).glob(f"kin_{args.hook}_L*_s0.pt")), map_location="cpu",
                    weights_only=False)["is_train"]):
                raise SystemExit(f"{path}: train / held-out split differs from seed 0")
            scores = criteria.alignment_scores(sae, H["acts"]["kin"], H, args.device)
            rows = label_rows(args.hook, L, k, seed, scores)
            with open(out / f"{args.hook}_L{L}_k{k}_s{seed}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            n_al = sum(r["best_spearman"] >= 0.3 for r in rows)
            print(f"L{L} k{k} s{seed}: {len(rows)} eligible, {n_al} aligned (best |Spearman| >= 0.3); "
                  f"eligible by the checkpoint's heldout_freq: {int((np.asarray(ck['heldout_freq']) >= 1e-4).sum())}",
                  flush=True)
            if seed == 0 and args.check_dir:
                c = checks[f"L{L}_k{k}"] = compare(rows, Path(args.check_dir) / f"{args.hook}_L{L}_k{k}.csv")
                print(f"L{L} k{k} seed-0 check: {c}", flush=True)
    if checks:
        (out / "seed0_check.json").write_text(json.dumps(checks, indent=1))
        if not all(c["exact"] for c in checks.values()):
            print("seed 0 does NOT reproduce the criteria labels exactly", flush=True)
            sys.exit(2)
        print("seed 0 reproduces the criteria labels exactly", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
