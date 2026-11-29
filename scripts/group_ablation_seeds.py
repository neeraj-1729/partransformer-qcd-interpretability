#!/usr/bin/env python3
"""Cross-seed rule and exploratory items of WP3e (PLAN.md section 5) from the per-seed group ablations.

Reads, per config, seed 0 from --seed0 (WP3c: L{L}_k{k}.json, decision.json) and seeds 1, 2 from
--rundir (L{L}_k{k}_s{s}.json, decision_s{s}.json), applies the registered cross-seed rule (an
observable group is replicated if claimed in at least 2 of 3 seeds; a seed failing rule 1 or 2 claims
nothing; a group under 10 latents is not tested and so not claimed), and computes the exploratory items:
(i) group sizes and decoded energies per seed (on the matching jets, as for the null), (ii) subspace
overlap of two seeds' groups of the same observable against 999 pairs of random eligible groups of the
same sizes, one-sided p, (iii) the fraction of a group's latents with a decoder |cos| > 0.9 partner in
the other seed's group. Writes small CSV and JSON tables to --rundir.

Example:
    python3 scripts/group_ablation_seeds.py data/jetclass/*.root --device cuda -o runs/group_ablation_seeds
"""
import argparse
import csv
import json
import sys
import time
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import group_ablation as ga  # noqa: E402
from jetsae import groups  # noqa: E402
from jetsae.model import load_part  # noqa: E402

SEEDS = (0, 1, 2)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--configs", nargs="+", default=["1024:8", "4096:16", "4096:32"])
    ap.add_argument("--seed0", default="runs/group_ablation")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--criteria", default="runs/criteria")
    ap.add_argument("--seed-labels", default="runs/group_ablation_seeds/labels")
    ap.add_argument("--match-first", type=int, default=20000)
    ap.add_argument("--match-jets", type=int, default=1000)
    ap.add_argument("--n-null", type=int, default=999)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("-o", "--rundir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    run = Path(args.rundir)
    root = Path(__file__).resolve().parent.parent
    model = load_part("kin", root / "models", args.device)
    match = ga.read_jets(sorted(args.files), args.match_first, args.match_jets, model, args)
    print(f"{len(match['label'])} matching jets ({time.time() - t0:.0f} s)", flush=True)

    per_seed, configs_rows, cross_rows, size_rows, overlap_rows, summary = [], [], [], [], [], {}
    for config in args.configs:
        L, k = map(int, config.split(":"))
        res, dec, grp, dec_w, elig, energy = {}, {}, {}, {}, {}, {}
        for s in SEEDS:
            d = Path(args.seed0) if s == 0 else run
            stem = groups.result_name(L, k, s)
            res[s] = json.loads((d / f"{stem}.json").read_text())
            assert res[s].get("seed", 0) == s and res[s]["n_null"] == args.n_null
            dec[s] = json.loads((d / ("decision.json" if s == 0 else f"decision_s{s}.json")).read_text())[stem]
            assert dec[s] == groups.decide(res[s]), f"{stem}: stored decision differs from the rules"
            grp[s] = {n: np.array(g["latents"]) for n, g in res[s]["groups"].items() if g["kind"] == "physics"}
            latents, observables, rho = ga.read_labels(groups.labels_file(args.criteria, args.seed_labels,
                                                                          ga.HOOK, L, k, s))
            assert {n: list(g) for n, g in groups.physics_groups(latents, observables, rho).items()} == \
                   {n: list(g) for n, g in grp[s].items()}, f"{stem}: groups differ from the labels"
            elig[s] = np.sort(latents)
            sae = ga.load_sae(Path(args.saes) / groups.sae_file(ga.HOOK, L, k, s), args.device)
            dec_w[s] = sae.dec.weight.detach().cpu().numpy().astype(np.float64)  # (C, L)
            log_e, _, _ = ga.matching_stats(sae, match, elig[s], args.device)
            energy[s] = 10.0 ** log_e
            del sae
            torch.cuda.empty_cache() if args.device.startswith("cuda") else None

            g_all = res[s]["groups"]
            ctrl = {n: g for n, g in g_all.items() if g["kind"] == "negative"}
            configs_rows.append(dict(
                config=f"L{L}_k{k}", seed=s, n_eligible=res[s]["n_eligible"], n_physics_groups=len(grp[s]),
                base_accuracy=res[s]["base_accuracy"],
                positive_accuracy_after=res[s]["positive_control"]["accuracy_after"],
                positive_loss=res[s]["positive_control"]["accuracy_loss"], rule1_pipeline_ok=dec[s]["pipeline_ok"],
                p_jet_phi=ctrl.get("control_jet_phi", {}).get("p_value"),
                p_jet_eta=ctrl.get("control_jet_eta", {}).get("p_value"),
                control_size=next(iter(ctrl.values()))["size"] if ctrl else 0, rule2_calibrated=dec[s]["calibrated"],
                bh_rejected=";".join(dec[s]["rejected"]), poorly_matched=";".join(dec[s]["poorly_matched"]),
                claimed=";".join(dec[s]["claimed"])))
            e_elig = float(energy[s][elig[s]].sum())
            for n, g in sorted(g_all.items(), key=lambda kv: (kv[1]["kind"] != "physics", kv[0])):
                ex = g.get("exploratory_aligned_null", {})
                per_seed.append(dict(
                    config=f"L{L}_k{k}", seed=s, group=n, kind=g["kind"], size=g["size"],
                    accuracy_loss=g["accuracy_loss"], null_mean=g["null"]["mean"], null_q95=g["null"]["q95"],
                    null_max=g["null"]["max"], p_value=g["p_value"], energy_ratio=g["energy_ratio"],
                    bh_rejected=n in dec[s]["rejected"], energy_matched=n not in dec[s]["poorly_matched"]
                    if g["kind"] == "physics" else "", claimed=n in dec[s]["claimed"],
                    mean_abs_dlogit=g["mean_abs_dlogit"], exploratory_aligned_p=ex.get("p_value"),
                    exploratory_aligned_energy_ratio=ex.get("energy_ratio")))
                if g["kind"] == "physics":
                    e = float(energy[s][g["latents"]].sum())
                    size_rows.append(dict(config=f"L{L}_k{k}", seed=s, group=n, size=g["size"], decoded_energy=e,
                                          energy_fraction_of_eligible=e / e_elig,
                                          mean_log10_energy=float(np.log10(energy[s][g["latents"]]).mean())))

        cs = groups.cross_seed(dec, {s: set(grp[s]) for s in SEEDS})
        summary[f"L{L}_k{k}"] = dict(
            replicated_3_of_3=sorted(n for n, c in cs.items() if c["n_claimed"] == 3),
            replicated_2_of_3=sorted(n for n, c in cs.items() if c["n_claimed"] == 2),
            claimed_in_one_seed=sorted(n for n, c in cs.items() if c["n_claimed"] == 1),
            never_claimed=sorted(n for n, c in cs.items() if c["n_claimed"] == 0),
            per_seed={s: dict(pipeline_ok=dec[s]["pipeline_ok"], calibrated=dec[s]["calibrated"],
                              claimed=dec[s]["claimed"], poorly_matched=dec[s]["poorly_matched"]) for s in SEEDS},
            cross_seed=cs)
        for n, c in cs.items():
            cross_rows.append(dict(config=f"L{L}_k{k}", group=n,
                                   **{f"size_s{s}": len(grp[s][n]) if n in grp[s] else 0 for s in SEEDS},
                                   **{f"claimed_s{s}": s in c["claimed"] for s in SEEDS},
                                   n_claimed=c["n_claimed"], replicated=c["replicated"]))

        # (ii), (iii): every observable with a tested group in both seeds of a pair
        for a, b in combinations(SEEDS, 2):
            for n in sorted(set(grp[a]) & set(grp[b])):
                da, db = dec_w[a][:, grp[a][n]], dec_w[b][:, grp[b][n]]
                obs = groups.subspace_overlap(da, db)
                rng = np.random.default_rng([0, zlib.crc32(f"L{L}_k{k}_{n}_s{a}_s{b}".encode())])
                null = groups.overlap_null(dec_w[a], dec_w[b], elig[a], elig[b], da.shape[1], db.shape[1],
                                           args.n_null, rng)
                overlap_rows.append(dict(
                    config=f"L{L}_k{k}", group=n, seed_a=a, seed_b=b, size_a=da.shape[1], size_b=db.shape[1],
                    replicated=cs[n]["replicated"], claimed_a=a in cs[n]["claimed"], claimed_b=b in cs[n]["claimed"],
                    overlap=obs, null_mean=float(null.mean()), null_q95=float(np.quantile(null, 0.95)),
                    null_max=float(null.max()), p_value=groups.perm_p(obs, null),
                    full_span=bool(min(da.shape[1], db.shape[1]) >= da.shape[0]),
                    partner_frac_a_in_b=groups.partner_fraction(da, db),
                    partner_frac_b_in_a=groups.partner_fraction(db, da)))
        s_ = summary[f"L{L}_k{k}"]
        print(f"L{L} k{k}: 3/3 {s_['replicated_3_of_3']}, 2/3 {s_['replicated_2_of_3']}, "
              f"1/3 {s_['claimed_in_one_seed']} ({time.time() - t0:.0f} s)", flush=True)

    write_csv(run / "configs.csv", configs_rows)
    write_csv(run / "per_seed_groups.csv", per_seed)
    write_csv(run / "cross_seed.csv", cross_rows)
    write_csv(run / "group_sizes_energies.csv", size_rows)
    write_csv(run / "subspace_overlap.csv", overlap_rows)
    (run / "cross_seed.json").write_text(json.dumps(summary, indent=1, default=int))
    for r in overlap_rows:
        if r["replicated"]:
            print(f"{r['config']} {r['group']:14s} s{r['seed_a']}-s{r['seed_b']} sizes {r['size_a']}/{r['size_b']} "
                  f"overlap {r['overlap']:.3f} (null {r['null_mean']:.3f}, q95 {r['null_q95']:.3f}, p {r['p_value']:.3f}"
                  f"{', full span' if r['full_span'] else ''}) partners {r['partner_frac_a_in_b']:.2f} / "
                  f"{r['partner_frac_b_in_a']:.2f}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
