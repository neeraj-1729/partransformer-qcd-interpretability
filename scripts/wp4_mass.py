#!/usr/bin/env python3
"""WP4 3d (WP4_CONTROLS.md): mass-removal nulls for ParT_kin.

Runs the WP3g variants (jetsae.masses) and the WP4 variants (jetsae.masses_wp4:
muons_pion_mass, matched_momentum_null) on the evaluation jets with the statistics of
scripts/mass_removal.py (imported: paired bootstrap, flips, per-class recall, BH over the 10
classes). For every variant it also records the mean absolute change, over real particles, of
each of the seven standardised ParT_kin particle inputs, and over real pairs (i != j), of the
four pairwise features of weaver-core 0.4.17 (ln kT, ln z, ln Delta, ln m^2; pairwise_lv_fts
with eps = 1e-8, as ParT computes them). Muon precision: |p| quantiles of the muons and the
shift of ln E - ln pT between the muon and the charged-pion mass.

Example:
    python3 scripts/wp4_mass.py data/jetclass/*.root --device cuda -o runs/wp4/mass
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import mass_removal as mr  # noqa: E402
from jetsae import bootstrap as bs  # noqa: E402
from jetsae import groups, inputs, irc, masses, masses_wp4  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part  # noqa: E402

MUON_MASS = 0.1056583755
PAIR_NAMES = ["ln_kT", "ln_z", "ln_delta", "ln_m2"]


@torch.no_grad()
def pair_features(vec, real, dev, bs_=256):
    """Yield (features (b, 4, p, p), real mask (b, p)) per batch: weaver's pairwise_lv_fts on the input vectors."""
    from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
    for s in range(0, len(vec), bs_):
        m = torch.from_numpy(real[s:s + bs_]).to(dev)
        p = int(m.sum(1).max())
        v = torch.from_numpy(vec[s:s + bs_, :, :p]).to(dev)
        yield pairwise_lv_fts(v.unsqueeze(-1), v.unsqueeze(-2), num_outputs=4, eps=1e-8), m[:, :p]


def input_shift(base, pert, dev):
    """Sums of |change| of each standardised particle input (real particles) and pairwise feature
    (real pairs i != j), with the particle and pair counts."""
    fb, vb, mb = base
    fp, vp, mp = pert
    assert np.array_equal(mb, mp)
    real = mb[:, 0] > 0
    d = np.abs(fp.astype(np.float64) - fb).transpose(0, 2, 1)[real]  # (T, 7)
    row = {n: float(d[:, i].sum()) for i, (n, *_) in enumerate(inputs.KIN_FEATURES)}
    row["n_particles"] = int(real.sum())
    tot, npair = np.zeros(4), 0
    for (a, m), (b, _) in zip(pair_features(vb, real, dev), pair_features(vp, real, dev)):
        pm = m[:, :, None] & m[:, None, :]
        pm &= ~torch.eye(pm.shape[-1], dtype=torch.bool, device=pm.device)[None]
        tot += (b - a).double().abs().permute(0, 2, 3, 1)[pm].sum(0).cpu().numpy()
        npair += int(pm.sum())
    row.update({n: float(tot[i]) for i, n in enumerate(PAIR_NAMES)})
    row["n_pairs"] = npair
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--sets", nargs="+", default=["none"] + masses.VARIANTS + masses_wp4.VARIANTS)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=mr.PERM_SEED)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    args.variant = "kin"
    t0 = time.time()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_part("kin", ROOT / "models", args.device)
    logits = {s: [] for s in args.sets}
    labels, shifts, mm_unchanged, mm_massive = [], {s: [] for s in args.sets[1:]}, [], []
    mu_p, mu_e_shift, mu_std_ulp, n_mu_tot = [], [], [], 0
    for i, f in enumerate(sorted(args.files)):
        d = read_jetclass(f, max_jets=args.eval_jets, first_jet=args.eval_first, extra=True)
        labels.append(d["label"])
        base_inp = inputs.build_inputs(d["p4"], d["mask"], "kin")
        for s in args.sets:
            rng = np.random.default_rng([args.perm_seed, i])
            p4 = masses_wp4.variant(d["p4"], d["mask"], s, extra=d["extra"], rng=rng)
            if s == "matched_momentum_null":
                _, a, b = masses_wp4.matched_momentum_null(d["p4"], d["mask"])
                mm_unchanged.append((a, int((d["mask"] > 0).sum())))
                mm_massive.append(b)
            elif s != "none":
                assert np.array_equal(p4[:, :3], d["p4"][:, :3])
            logits[s].append(mr.logits_of(model, p4, d["mask"], d["extra"], args))
            if s != "none":
                shifts[s].append(input_shift(base_inp, inputs.build_inputs(p4, d["mask"], "kin"), args.device))
        # muon precision
        mu = (d["extra"]["part_isMuon"] > 0.5) & (d["mask"] > 0)
        p = masses.momentum(d["p4"])[mu]
        e_mu, e_pi = np.sqrt(p ** 2 + MUON_MASS ** 2), np.sqrt(p ** 2 + masses.PION_MASS ** 2)
        mu_p.append(p)
        mu_e_shift.append(np.log(e_pi) - np.log(e_mu))
        x_mu = np.float32((np.log(e_mu) - 2.0) * 0.7)  # standardised part_e_log (inputs.KIN_FEATURES)
        mu_std_ulp.append(np.spacing(np.abs(x_mu)).astype(np.float64))
        print(f"{Path(f).name}: {len(d['label'])} jets ({time.time() - t0:.0f} s)", flush=True)
    labels = np.concatenate(labels)
    logits = {s: np.concatenate(v) for s, v in logits.items()}
    np.savez_compressed(out / "logits.npz", labels=labels, **logits)

    counts = irc.bootstrap_counts(len(labels), args.n_boot, args.boot_seed).astype(np.float64)
    res = dict(variant="kin", n_eval_jets=int(len(labels)), n_boot=args.n_boot, sets={}, args=vars(args))
    base_pt, base_dr = mr.summarise(logits["none"], labels, counts)
    rows = []
    for s in args.sets:
        pt, dr = (base_pt, base_dr) if s == "none" else mr.summarise(logits[s], labels, counts)
        r = dict(accuracy=mr.with_ci(pt["accuracy"], dr["accuracy"]), auc_macro_ovr=mr.with_ci(pt["auc"], dr["auc"]),
                 recall=dict(zip(mr.CLASSES, mr.with_ci(pt["recall"], dr["recall"]))))
        if s != "none":
            flip = logits[s].argmax(1) != logits["none"].argmax(1)
            d_rec = dr["recall"] - base_dr["recall"]
            p = bs.two_sided_p(d_rec)
            rej = groups.bh({c: float(p[k]) for k, c in enumerate(mr.CLASSES) if not np.isnan(p[k])}, q=0.05)
            r.update(
                d_accuracy=mr.with_ci(pt["accuracy"] - base_pt["accuracy"], dr["accuracy"] - base_dr["accuracy"]),
                p_accuracy=float(bs.two_sided_p(dr["accuracy"] - base_dr["accuracy"])),
                d_auc=mr.with_ci(pt["auc"] - base_pt["auc"], dr["auc"] - base_dr["auc"]),
                p_auc=float(bs.two_sided_p(dr["auc"] - base_dr["auc"])),
                flip_rate=mr.with_ci(flip.mean(), counts @ flip / counts.sum(1)),
                d_recall={c: dict(**v, p=float(p[k]), bh_claimed=c in rej)
                          for k, (c, v) in enumerate(zip(mr.CLASSES, mr.with_ci(pt["recall"] - base_pt["recall"], d_rec)))},
                claimed_classes=sorted(rej, key=mr.CLASSES.index))
            for k, c in enumerate(mr.CLASSES):
                rows.append(dict(set=s, cls=c, recall_base=base_pt["recall"][k], recall=pt["recall"][k],
                                 d_recall=r["d_recall"][c]["value"], ci_lo=r["d_recall"][c]["ci"][0],
                                 ci_hi=r["d_recall"][c]["ci"][1], p=r["d_recall"][c]["p"],
                                 bh_claimed=r["d_recall"][c]["bh_claimed"]))
        res["sets"][s] = r
        print(f"{s:22s} acc {pt['accuracy']:.4f}" + ("" if s == "none" else
              f" | d acc {r['d_accuracy']['value']:+.4f} {r['d_accuracy']['ci']} flips {r['flip_rate']['value']:.4f} "
              f"| BH claims {len(r['claimed_classes'])}"), flush=True)
    if mm_unchanged:
        n = sum(b for _, b in mm_unchanged)
        res["matched_momentum_null"] = dict(fraction_unchanged_p_below_m=sum(a * b for a, b in mm_unchanged) / n,
                                            fraction_massive=float(np.average(mm_massive, weights=[b for _, b in mm_unchanged])))
    p, de, ulp = np.concatenate(mu_p), np.concatenate(mu_e_shift), np.concatenate(mu_std_ulp)
    res["muon_precision"] = dict(
        n_muons=int(len(p)), p_quantiles={str(q): float(np.quantile(p, q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)},
        shift_ln_e_minus_ln_pt_quantiles={str(q): float(np.quantile(de, q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)},
        **{"fraction_shift_above_1e-5": float((de > 1e-5).mean())},
        fraction_standardised_shift_above_float32_spacing=float((0.7 * de > ulp).mean()),
        standardised_float32_spacing_median=float(np.median(ulp)))
    print("muon precision:", json.dumps(res["muon_precision"]), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    srows = []
    for s, lst in shifts.items():
        npart, npair = sum(r["n_particles"] for r in lst), sum(r["n_pairs"] for r in lst)
        srows.append(dict(set=s, **{n: sum(r[n] for r in lst) / npart for n, *_ in inputs.KIN_FEATURES},
                          **{n: sum(r[n] for r in lst) / npair for n in PAIR_NAMES}, n_particles=npart, n_pairs=npair))
    with open(out / "input_shifts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    for r in srows:
        print("shift", r, flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
