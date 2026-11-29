#!/usr/bin/env python3
"""Classifiers on the known observables alone (WP3f, PLAN.md section 5; CPU only).

Features are the WP3b `known_all` concept, computed exactly as `concept_erasure.py`
does (`observables.basic` with the file's jet variables, `observables.efps` d <= 5,
log EFPs clipped at 1e-12, then m_J, m_SD, tau21, tau32, n_const, p_T D, w in the
WP3b column order); the exploratory set adds tau1-tau4 (file values). Fit jets
20,000-23,999 of each file (200k), evaluation jets 24,000-24,999 (50k). A fixed,
class-stratified 10% of the fit jets (seed 0) is the early-stopping set for every
classifier; the rest trains:
  (a) HistGradientBoostingClassifier(max_iter=2000, learning_rate=0.05, max_leaf_nodes=63,
      early stopping on the 10% set, other settings default);
  (b) MLP 3 x 256 ReLU, Adam 1e-3, batch 1024, standardised inputs, early stopping on the
      10% set (validation loss, patience 10, best epoch restored, at most 200 epochs);
  (c) multinomial logistic regression (lbfgs, C = 1, standardised inputs).
Learning curve: the first 1,000 / 2,000 / 4,000 fit jets of each file (50k / 100k / 200k).
Accuracy, macro one-vs-rest AUC and per-class recall with 95% CIs from 1,000 bootstrap
resamples of the evaluation jets, shared by all classifiers (paired differences).

Example:
    python3 scripts/known_classifiers.py data/jetclass/*.root --n-jobs 6 -o runs/known_classifiers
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
from jetsae import bootstrap as bs  # noqa: E402
from jetsae import irc, observables  # noqa: E402
from jetsae.data import LABELS, read_jetclass  # noqa: E402

SCALARS = ["mass", "sdmass", "tau21", "tau32", "n_constituents", "ptd", "width"]  # = concept_erasure.SCALARS
EXTRA_TAUS = ["tau1", "tau2", "tau3", "tau4"]
CLASSES = [c[6:] for c in LABELS]
PART_KIN_ACCURACY = 0.7461
SIZES = (1000, 2000, 4000)


def features(files, first, n, n_jobs, dmax=5):
    """known_all (N, 108), the exploratory tau1-tau4 (N, 4), labels and per-file jet index."""
    known, taus, labels, pos = [], [], [], []
    for f in files:
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=False)
        obs = observables.basic(d["p4"], d["mask"], d["jet"])
        efp, _ = observables.efps(d["p4"], d["mask"], dmax=dmax, n_jobs=n_jobs)
        known.append(np.column_stack([np.log(np.clip(efp, 1e-12, None))] + [obs[k] for k in SCALARS]))
        taus.append(np.column_stack([obs[k] for k in EXTRA_TAUS]))
        labels.append(d["label"])
        pos.append(np.arange(len(d["label"])))
        print(f"{Path(f).name} jets {first}-{first + len(d['label']) - 1}", flush=True)
    return np.concatenate(known), np.concatenate(taus), np.concatenate(labels), np.concatenate(pos)


def check_against_wp3b(files, n_jobs, device="cpu", n=40):
    """Max |difference| between our features and concept_erasure's known_all columns on n jets of two files."""
    import concept_erasure as ce
    from jetsae.model import load_part

    model = load_part("kin", Path(__file__).resolve().parent.parent / "models", device)
    args = argparse.Namespace(batch_size=256, device=device, efp_dmax=5, n_jobs=n_jobs)
    diffs = []
    for f in files[:1] + files[-1:]:
        ours, _, _, _ = features([f], 20000, n, n_jobs)
        _, _, conc, _ = next(ce.read_block([f], 20000, n, "kin", model, ["cls_blocks.1"], args))
        z, _, _ = ce.concept_matrix("known_all", conc, None)
        assert ce.SCALARS == SCALARS and z.shape == ours.shape
        diffs.append(float(np.abs(z - ours).max()))
    return max(diffs)


def val_split(labels, frac=0.1, seed=0):
    """Boolean mask of a class-stratified random fraction of the rows."""
    rng = np.random.default_rng(seed)
    val = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        val[rng.choice(idx, int(round(frac * len(idx))), replace=False)] = True
    return val


def fit_hgb(Xtr, ytr, Xva, yva, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=2000, learning_rate=0.05, max_leaf_nodes=63, early_stopping=True,
                                         random_state=seed)
    clf.fit(Xtr, ytr, X_val=Xva, y_val=yva)
    return clf.predict_proba, dict(n_iter=int(clf.n_iter_))


def fit_mlp(Xtr, ytr, Xva, yva, seed=0, max_epochs=200, patience=10, batch=1024, threads=None):
    import torch
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    tr = torch.from_numpy((Xtr - mu) / sd).float(), torch.from_numpy(ytr).long()
    va = torch.from_numpy((Xva - mu) / sd).float(), torch.from_numpy(yva).long()
    d = Xtr.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    best, best_state, bad, epoch = np.inf, None, 0, 0
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, max_epochs + 1):
        net.train()
        perm = torch.randperm(len(tr[0]), generator=gen)
        for s in range(0, len(perm), batch):
            i = perm[s:s + batch]
            opt.zero_grad()
            lossf(net(tr[0][i]), tr[1][i]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(va[0]), va[1]))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def proba(X):
        with torch.no_grad():
            return torch.softmax(net(torch.from_numpy((X - mu) / sd).float()), 1).double().numpy()
    return proba, dict(epochs=epoch, best_val_loss=best)


def fit_logreg(Xtr, ytr, Xva, yva, seed=0):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    clf = LogisticRegression(C=1.0, max_iter=5000, random_state=seed)
    clf.fit((Xtr - mu) / sd, ytr)
    return (lambda X: clf.predict_proba((X - mu) / sd)), dict(n_iter=int(np.max(clf.n_iter_)))


FITS = {"hgb": fit_hgb, "mlp": fit_mlp, "logreg": fit_logreg}


def evaluate(prob, labels, counts):
    pred = prob.argmax(1)
    one = np.ones((1, len(labels)))
    draws = dict(accuracy=bs.weighted_accuracy(pred, labels, counts), auc=bs.weighted_macro_auc(prob, labels, counts),
                 recall=bs.weighted_recall(pred, labels, counts))
    point = dict(accuracy=float(bs.weighted_accuracy(pred, labels, one)[0]),
                 auc=float(bs.weighted_macro_auc(prob, labels, one)[0]),
                 recall=bs.weighted_recall(pred, labels, one)[0])
    return point, draws


def ci(v, d):
    lo, hi = bs.ci(d)
    return dict(value=float(v), ci=[float(lo), float(hi)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--fit-first", type=int, default=20000)
    ap.add_argument("--fit-jets", type=int, default=4000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="fit jets per file, learning curve")
    ap.add_argument("--classifiers", nargs="+", default=list(FITS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--part-logits", default="runs/mass_removal/raw/logits.npz",
                    help="ParT_kin logits on the same evaluation jets (WP3g 'none'), for paired differences")
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.outdir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    files = sorted(args.files)
    cache = out / "raw" / f"features_{args.fit_jets}_{args.eval_jets}.npz"
    if cache.exists():
        z = np.load(cache)
        fit = (z["fit_known"], z["fit_taus"], z["fit_label"], z["fit_pos"])
        ev = (z["ev_known"], z["ev_taus"], z["ev_label"], z["ev_pos"])
    else:
        fit = features(files, args.fit_first, args.fit_jets, args.n_jobs)
        ev = features(files, args.eval_first, args.eval_jets, args.n_jobs)
        np.savez(cache, **{f"fit_{k}": a for k, a in zip(("known", "taus", "label", "pos"), fit)},
                 **{f"ev_{k}": a for k, a in zip(("known", "taus", "label", "pos"), ev)})
    print(f"features: fit {fit[0].shape}, eval {ev[0].shape}, finite {np.isfinite(fit[0]).all()} "
          f"{np.isfinite(ev[0]).all()} ({time.time() - t0:.0f} s)", flush=True)
    check = check_against_wp3b(files, args.n_jobs)
    print(f"check against concept_erasure known_all columns: max |diff| {check:.3g}", flush=True)
    if check > 1e-9:
        sys.exit("features differ from the WP3b known_all concept")

    y_ev = ev[2]
    counts = irc.bootstrap_counts(len(y_ev), args.n_boot, 0).astype(np.float64)
    part = None
    if Path(args.part_logits).exists():
        z = np.load(args.part_logits)
        if np.array_equal(z["labels"], y_ev):
            part = evaluate(bs.softmax(z["none"]), y_ev, counts)
    res = dict(n_fit_jets_max=int(len(fit[2])), n_eval_jets=int(len(y_ev)), n_boot=args.n_boot,
               part_kin_reference=PART_KIN_ACCURACY, check_max_abs_diff=check, runs={}, args=vars(args))
    if part:
        res["part_kin_rebuild"] = dict(accuracy=ci(part[0]["accuracy"], part[1]["accuracy"]),
                                       auc=ci(part[0]["auc"], part[1]["auc"]))
    rows, draws_acc = [], {}
    plans = [(feat, size, c) for size in sorted(args.sizes) for c in args.classifiers for feat in ("known_all",)]
    plans += [("known_all_taus", max(args.sizes), c) for c in args.classifiers]
    for feat, size, name in plans:
        t1 = time.time()
        sel = fit[3] < size
        X = fit[0] if feat == "known_all" else np.column_stack([fit[0], fit[1]])
        Xe = ev[0] if feat == "known_all" else np.column_stack([ev[0], ev[1]])
        X, y = X[sel], fit[2][sel]
        va = val_split(y)
        kw = dict(threads=args.n_jobs) if name == "mlp" else {}
        proba, info = FITS[name](X[~va], y[~va], X[va], y[va], **kw)
        prob = proba(Xe)
        pt, dr = evaluate(prob, y_ev, counts)
        key = f"{feat}/{name}/{len(y)}"
        draws_acc[key] = dr
        r = dict(features=feat, classifier=name, n_fit=int(len(y)), n_train=int((~va).sum()), n_val=int(va.sum()),
                 accuracy=ci(pt["accuracy"], dr["accuracy"]), auc_macro_ovr=ci(pt["auc"], dr["auc"]),
                 recall={c: ci(v, d) for c, v, d in zip(CLASSES, pt["recall"], dr["recall"].T)},
                 fit_info=info, seconds=time.time() - t1)
        if part:
            r["part_minus_this"] = dict(accuracy=ci(part[0]["accuracy"] - pt["accuracy"],
                                                    part[1]["accuracy"] - dr["accuracy"]),
                                        auc=ci(part[0]["auc"] - pt["auc"], part[1]["auc"] - dr["auc"]))
        res["runs"][key] = r
        rows.append(dict(features=feat, classifier=name, n_fit=len(y), accuracy=pt["accuracy"],
                         acc_lo=r["accuracy"]["ci"][0], acc_hi=r["accuracy"]["ci"][1], auc=pt["auc"],
                         auc_lo=r["auc_macro_ovr"]["ci"][0], auc_hi=r["auc_macro_ovr"]["ci"][1],
                         **{f"recall_{c}": v for c, v in zip(CLASSES, pt["recall"])}, **info))
        print(f"{key:28s} acc {pt['accuracy']:.4f} {r['accuracy']['ci']} auc {pt['auc']:.4f} {info} "
              f"({time.time() - t1:.0f} s)", flush=True)

    big = max(args.sizes) * len(files)
    best = max(("hgb", "mlp"), key=lambda c: res["runs"][f"known_all/{c}/{big}"]["accuracy"]["value"]) \
        if all(f"known_all/{c}/{big}" in res["runs"] for c in ("hgb", "mlp")) else None
    if best:
        L = res["runs"][f"known_all/{best}/{big}"]["accuracy"]["value"]
        curve = {}
        sizes = sorted(args.sizes)
        for a, b in zip(sizes[:-1], sizes[1:]):
            ka, kb = f"known_all/{best}/{a * len(files)}", f"known_all/{best}/{b * len(files)}"
            d = draws_acc[kb]["accuracy"] - draws_acc[ka]["accuracy"]
            v = res["runs"][kb]["accuracy"]["value"] - res["runs"][ka]["accuracy"]["value"]
            curve[f"{a * len(files)}->{b * len(files)}"] = dict(**ci(v, d), p=float(bs.two_sided_p(d)))
        res["reading"] = dict(best=best, L=L, gap=PART_KIN_ACCURACY - L, learning_curve_gain=curve)
        print("reading:", res["reading"], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
