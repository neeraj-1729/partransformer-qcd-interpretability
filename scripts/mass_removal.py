#!/usr/bin/env python3
"""Removing generator masses from the constituent 4-vectors (WP3g; WP3h (iii) with --variant full).

On the evaluation jets (24,000-24,999 of each file), ParT is run on the unmodified
jets and on each registered mass variant (`jetsae.masses`): every constituent
massless, only muons massless, charged hadrons at the pion mass, and the control
with masses permuted among the constituents of each jet. Only energies change
(3-momenta are kept); inputs are rebuilt with `jetsae.inputs` and the
constituent-sum jet axis, as in WP3d. Per variant: accuracy, macro one-vs-rest
AUC and per-class recall with 95% CIs, and paired-bootstrap changes against the
unmodified jets (same 1,000 resamples for every set), the prediction-flip rate,
two-sided p per class and BH at q = 0.05 over the 10 classes.

Example:
    python3 scripts/mass_removal.py data/jetclass/*.root --device cuda -o runs/mass_removal
    python3 scripts/mass_removal.py data/jetclass/*.root --variant full --sets none massless permuted_mass \
        --device cuda -o runs/part_full/mass_removal
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import bootstrap as bs  # noqa: E402
from jetsae import groups, inputs, irc, masses  # noqa: E402
from jetsae.data import LABELS, read_jetclass  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402

CLASSES = [c[6:] for c in LABELS]
SEMILEPTONIC = ["Hqql", "Tbl"]
PERM_SEED = 20261125


def logits_of(model, p4, mask, extra, args):
    feats, vecs, m = inputs.build_inputs(p4, mask, args.variant, extra=extra if args.variant != "kin" else None)
    logits, _ = run(model, feats, vecs, m, batch_size=args.batch_size, device=args.device)
    return logits.astype(np.float64)


def summarise(logits, labels, counts):
    pred, prob = logits.argmax(1), bs.softmax(logits)
    draws = dict(accuracy=bs.weighted_accuracy(pred, labels, counts),
                 auc=bs.weighted_macro_auc(prob, labels, counts),
                 recall=bs.weighted_recall(pred, labels, counts))
    one = np.ones((1, len(labels)))
    point = dict(accuracy=float(bs.weighted_accuracy(pred, labels, one)[0]),
                 auc=float(bs.weighted_macro_auc(prob, labels, one)[0]),
                 recall=bs.weighted_recall(pred, labels, one)[0])
    return point, draws


def with_ci(point, draws):
    lo, hi = bs.ci(draws)
    if np.ndim(point) == 0:
        return dict(value=float(point), ci=[float(lo), float(hi)])
    return [dict(value=float(p), ci=[float(a), float(b)]) for p, a, b in zip(point, lo, hi)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--variant", default="kin", choices=["kin", "full"])
    ap.add_argument("--sets", nargs="+", default=["none"] + masses.VARIANTS)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=PERM_SEED)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    if args.sets[0] != "none":
        sys.exit("the first set must be 'none' (the unmodified jets)")
    t0 = time.time()
    out = Path(args.outdir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    model = load_part(args.variant, Path(__file__).resolve().parent.parent / "models", args.device)

    logits = {s: [] for s in args.sets}
    labels, n_mu, n_ch = [], [], []
    for i, f in enumerate(sorted(args.files)):
        d = read_jetclass(f, max_jets=args.eval_jets, first_jet=args.eval_first, extra=True)
        labels.append(d["label"])
        n_mu.append(((d["extra"]["part_isMuon"] > 0.5) & (d["mask"] > 0)).sum(1))
        n_ch.append(((d["extra"]["part_isChargedHadron"] > 0.5) & (d["mask"] > 0)).sum(1))
        for s in args.sets:
            rng = np.random.default_rng([args.perm_seed, i])
            p4 = masses.variant(d["p4"], d["mask"], s, extra=d["extra"], rng=rng)
            assert np.array_equal(p4[:, :3], d["p4"][:, :3])
            logits[s].append(logits_of(model, p4, d["mask"], d["extra"], args))
        print(f"{Path(f).name}: {len(d['label'])} jets ({time.time() - t0:.0f} s)", flush=True)
    labels = np.concatenate(labels)
    logits = {s: np.concatenate(v) for s, v in logits.items()}
    np.savez_compressed(out / "raw" / "logits.npz", labels=labels, **logits)
    n_mu, n_ch = np.concatenate(n_mu), np.concatenate(n_ch)

    counts = irc.bootstrap_counts(len(labels), args.n_boot, args.boot_seed).astype(np.float64)
    res = dict(variant=args.variant, n_eval_jets=int(len(labels)), n_boot=args.n_boot, sets={}, args=vars(args),
               muon_jet_fraction={c: float((n_mu[labels == k] > 0).mean()) for k, c in enumerate(CLASSES)})
    base_pt, base_dr = summarise(logits["none"], labels, counts)
    rows = []
    for s in args.sets:
        pt, dr = (base_pt, base_dr) if s == "none" else summarise(logits[s], labels, counts)
        r = dict(accuracy=with_ci(pt["accuracy"], dr["accuracy"]), auc_macro_ovr=with_ci(pt["auc"], dr["auc"]),
                 recall=dict(zip(CLASSES, with_ci(pt["recall"], dr["recall"]))))
        if s != "none":
            flip = logits[s].argmax(1) != logits["none"].argmax(1)
            d_rec = dr["recall"] - base_dr["recall"]
            p = bs.two_sided_p(d_rec)
            rej = groups.bh({c: float(p[k]) for k, c in enumerate(CLASSES) if not np.isnan(p[k])}, q=0.05)
            r.update(
                d_accuracy=with_ci(pt["accuracy"] - base_pt["accuracy"], dr["accuracy"] - base_dr["accuracy"]),
                p_accuracy=float(bs.two_sided_p(dr["accuracy"] - base_dr["accuracy"])),
                d_auc=with_ci(pt["auc"] - base_pt["auc"], dr["auc"] - base_dr["auc"]),
                p_auc=float(bs.two_sided_p(dr["auc"] - base_dr["auc"])),
                flip_rate=with_ci(flip.mean(), counts @ flip / counts.sum(1)),
                d_recall={c: dict(**v, p=float(p[k]), bh_claimed=c in rej)
                          for k, (c, v) in enumerate(zip(CLASSES, with_ci(pt["recall"] - base_pt["recall"], d_rec)))},
                claimed_classes=sorted(rej, key=CLASSES.index))
            drops = np.argsort(np.nan_to_num(pt["recall"] - base_pt["recall"], nan=np.inf))
            r["largest_drops"] = [CLASSES[k] for k in drops[:2]]
            r["semileptonic_expectation_held"] = set(r["largest_drops"]) == set(SEMILEPTONIC)
            for k, c in enumerate(CLASSES):
                rows.append(dict(set=s, cls=c, recall_base=base_pt["recall"][k], recall=pt["recall"][k],
                                 d_recall=r["d_recall"][c]["value"], ci_lo=r["d_recall"][c]["ci"][0],
                                 ci_hi=r["d_recall"][c]["ci"][1], p=r["d_recall"][c]["p"],
                                 bh_claimed=r["d_recall"][c]["bh_claimed"]))
        res["sets"][s] = r
        msg = f"{s:15s} acc {pt['accuracy']:.4f} auc {pt['auc']:.4f}"
        if s != "none":
            msg += (f" | d acc {r['d_accuracy']['value']:+.4f} {r['d_accuracy']['ci']} d auc {r['d_auc']['value']:+.4f}"
                    f" flips {r['flip_rate']['value']:.4f} | BH claims {r['claimed_classes']} "
                    f"largest drops {r['largest_drops']}")
        print(msg, flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
