#!/usr/bin/env python3
"""WP4 P1d-f (WP4_CONTROLS.md), from the WP3d run (runs/irc/raw) and weaver-core.

1d  For every original cls_blocks.1 readout of WP3d: held-out residual sd in units of sd(y),
    sqrt(1 - R^2_eval); signed mean shift <dy>/sd(y) with its 95% bootstrap CI (the WP3d
    resamples); R / residual-sd, on the five sets of 1c.
1e  The installed weaver-core pairwise_lv_fts source; the four pairwise features of the two
    daughters of the exact keep-mode split of the hardest constituent (median over jets); on the
    unperturbed evaluation jets, the smallest pairwise Delta R (rapidity-phi, as weaver) per jet,
    and the fraction of real pairs with ln Delta at the clamp (Delta <= eps = 1e-8).
1f  Histograms of per-jet |dy|/sd(y) for ParT_kin on col_keep_a0, col_keep_a0.01, soft_m0_f0.0001:
    mean over the ten classes of |dlogit|/sd, mass, EFP-mean (mean over the 101 EFP readouts of
    |dy|/sd) and n_constituents readouts, reference mass and n_constituents. 60 log-spaced bins
    1e-8 ... 1e1, plus exact-zero, underflow (0 < x < 1e-8) and overflow (> 10) counts.

Example:
    python3 scripts/wp4_irc_cpu.py data/jetclass/*.root --irc runs/irc -o runs/wp4
"""
import argparse
import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import irc_response as ir  # noqa: E402
import irc_tokens as it  # noqa: E402
from jetsae import irc  # noqa: E402

D_SETS = ["col_keep_a0", "col_scale_a0", "col_keep_a0.01", "soft_m0_f1e-05", "soft_m0_f0.0001"]
H_SETS = ["col_keep_a0", "col_keep_a0.01", "soft_m0_f0.0001"]
EPS = 1e-8


def readout_error(run, meta):
    base = np.load(run / "raw" / "unperturbed.npz")
    names = list(meta["probe_names"])
    sd = base["probe"].std(0)
    r2 = np.array(meta["probe_eval_r2"])
    resid = np.sqrt(np.clip(1 - r2, 0, None))
    N = len(base["label"])
    counts = irc.bootstrap_counts(N, meta["args"]["n_boot"], meta["args"]["boot_seed"]).astype(np.float64)
    efp = [i for i, n in enumerate(names) if n.startswith("efp")]
    rows = []
    for s in D_SETS:
        d = np.load(run / "raw" / f"{s}.npz")["d_probe"].astype(np.float64) / sd
        absd, sgn = np.abs(d), d
        for n in names[:7] + ["efp_mean"]:
            cols = efp if n == "efp_mean" else [names.index(n)]
            R, shift = absd[:, cols].mean(), sgn[:, cols].mean()
            dr = (counts @ sgn[:, cols] / N).mean(1)
            res_sd = float(resid[cols].mean())
            rows.append(dict(set=s, readout=n, residual_sd=res_sd, eval_r2=float(r2[cols].mean()), R=float(R),
                             signed_shift=float(shift), signed_shift_ci_lo=float(np.percentile(dr, 2.5)),
                             signed_shift_ci_hi=float(np.percentile(dr, 97.5)), R_over_residual_sd=float(R / res_sd)))
    return rows


def histograms(run, meta):
    base = np.load(run / "raw" / "unperturbed.npz")
    pn, rn = list(meta["probe_names"]), list(meta["ref_names"])
    sd = dict(logits=base["logits"].std(0), probe=base["probe"].std(0), ref=base["ref"].std(0))
    efp = [i for i, n in enumerate(pn) if n.startswith("efp")]
    edges = np.logspace(-8, 1, 61)
    out = dict(edges=edges)
    for s in H_SETS:
        d = np.load(run / "raw" / f"{s}.npz")
        a = {k: np.abs(d[f"d_{k}"].astype(np.float64)) / sd[k] for k in ("logits", "probe", "ref")}
        q = dict(logits_mean=a["logits"].mean(1), probe_mass=a["probe"][:, pn.index("mass")],
                 probe_efp_mean=a["probe"][:, efp].mean(1), probe_n_constituents=a["probe"][:, pn.index("n_constituents")],
                 ref_mass=a["ref"][:, rn.index("mass")], ref_n_constituents=a["ref"][:, rn.index("n_constituents")])
        for k, x in q.items():
            out[f"{s}__{k}"] = np.histogram(x, edges)[0]
            out[f"{s}__{k}__zero"] = np.array(int((x == 0).sum()))
            out[f"{s}__{k}__underflow"] = np.array(int(((x > 0) & (x < edges[0])).sum()))
            out[f"{s}__{k}__overflow"] = np.array(int((x > edges[-1]).sum()))
            out[f"{s}__{k}__n"] = np.array(len(x))
    return out


def split_handling(files, args):
    import weaver.nn.model.ParticleTransformer as wp

    src = inspect.getsource(wp.pairwise_lv_fts)
    src_m2 = inspect.getsource(wp.to_m2)
    src_rap = inspect.getsource(wp.to_ptrapphim)
    part_src = inspect.getsource(wp.PairEmbed.__init__)
    partial_lines = [ln.strip() for ln in part_src.splitlines() if "pairwise_lv_fts" in ln]
    print(src, src_m2, "\n".join(partial_lines), sep="\n", flush=True)
    ev = ir.read_block(files, args.eval_first, args.eval_jets, drop_full=True)
    p4, mask = ev["p4"], ev["mask"]
    p4s, ms, ok, parent, d2 = it.split_jets(p4, mask)
    rows = np.arange(len(p4))
    xi = torch.from_numpy(p4s[rows, :, parent]).double()[..., None]  # (N, 4, 1)
    xj = torch.from_numpy(p4s[rows, :, d2]).double()[..., None]
    f = wp.pairwise_lv_fts(xi.float(), xj.float(), num_outputs=4, eps=EPS)[..., 0].double().numpy()
    daughters = {n: float(np.median(f[:, i])) for i, n in enumerate(["ln_kT", "ln_z", "ln_delta", "ln_m2"])}
    daughters_frac_at_clamp = {n: float((f[:, i] <= np.log(EPS) + 1e-6).mean()) for i, n in
                               enumerate(["ln_kT", "ln_z", "ln_delta", "ln_m2"])}
    # smallest pairwise Delta R per unperturbed jet, and pairs at the clamp
    mins, n_pairs, n_clamp = [], 0, 0
    for s in range(0, len(p4), 500):
        v = torch.from_numpy(p4[s:s + 500]).float()
        m = torch.from_numpy(mask[s:s + 500] > 0)
        p = int(m.sum(1).max())
        v, m = v[..., :p], m[:, :p]
        _, rap, phi = wp.to_ptrapphim(v, False, eps=None).split((1, 1, 1), dim=1)
        delta = wp.delta_r2(rap.unsqueeze(-1), phi.unsqueeze(-1), rap.unsqueeze(-2), phi.unsqueeze(-2)).sqrt()[:, 0]
        pm = m[:, :, None] & m[:, None, :] & ~torch.eye(p, dtype=torch.bool)[None]
        n_pairs += int(pm.sum()) // 2
        n_clamp += int(((delta <= EPS) & pm).sum()) // 2
        mins.append(torch.where(pm, delta, torch.full_like(delta, np.inf)).flatten(1).min(1).values.double().numpy())
    mins = np.concatenate(mins)
    fin = mins[np.isfinite(mins)]
    return dict(
        weaver_version=__import__("weaver").__version__ if hasattr(__import__("weaver"), "__version__") else "0.4.17",
        pairwise_lv_fts_source=src, to_m2_source=src_m2, to_ptrapphim_source=src_rap,
        pair_embed_partial_lines=partial_lines, eps=EPS,
        exact_split_daughters_median=daughters, exact_split_daughters_fraction_at_clamp=daughters_frac_at_clamp,
        n_jets=int(len(p4)), n_split=int(ok.sum()),
        min_delta_quantiles={str(q): float(np.quantile(fin, q)) for q in (0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
        n_jets_single_particle=int((~np.isfinite(mins)).sum()),
        fraction_jets_min_delta_below={str(t): float((mins < t).mean()) for t in (1e-4, 1e-3, 1e-2)},
        n_pairs=n_pairs, fraction_pairs_ln_delta_at_clamp=n_clamp / n_pairs, n_pairs_at_clamp=n_clamp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--irc", default="runs/irc")
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    run, out = Path(args.irc), Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "response_meta.json").read_text())
    rows = readout_error(run, meta)
    with open(out / "readout_error.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("1d", r, flush=True)
    np.savez(out / "irc_hist.npz", **histograms(run, meta))
    sh = split_handling(sorted(args.files), args)
    (out / "split_handling.json").write_text(json.dumps(sh, indent=1))
    print("1e", json.dumps({k: v for k, v in sh.items() if "source" not in k}, indent=1), flush=True)


if __name__ == "__main__":
    main()
