#!/usr/bin/env python3
"""WP4 P3a-c (WP4_CONTROLS.md): concept correlations, conditional erasure and
known_all with binned scalars, ParT_kin cls_blocks.1.

Jets, activations, concepts, LEACE, the between-jet null and the probes are those of
scripts/concept_erasure.py (file jet axis, energyflow EFPs, 20 equal-population bins from the fit
jets, svd tol 0.01, 999 rank-matched nulls, probe completeness as in scripts/erasure_rules.py).

3a  Spearman matrix of mass, sdmass, width, tau2, tau21, tau32, n_constituents, ptd and the first
    principal component of the standardised 101 log EFPs (fit jets); 5-fold ridge from the
    standardised log EFPs to each scalar (R^2) and to its 20-bin one-hot (accuracy of the argmax).
3b  Increment loss(C and T) - loss(C) for five (T | C) pairs; null: erase C, refit the null sampler
    on the C-erased fit moments and erase a random subspace of rank rank(C and T) - rank(C) on top.
    One-sided p, BH at q = 0.05 over the five targets. Secondary: tau21 residualised against the
    additive bin means of (mass bins, n_constituents bins), 20 quantile bins, erased alone.
3c  known_all_binned (EFPs + 20-bin one-hots of the seven scalars) and known_all_massbinned (EFPs +
    one-hots of mass and sdmass + the other five scalars continuous).

Example:
    python3 scripts/wp4_erasure.py data/jetclass/*.root --device cuda --n-jobs 8 -o runs/wp4/erasure
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import concept_erasure as ce  # noqa: E402
from erasure_rules import PROBE_TOL, Q, bh  # noqa: E402
from jetsae import erasure, inputs, observables  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402

HOOK = "cls_blocks.1"
SCALARS = ce.SCALARS  # mass, sdmass, tau21, tau32, n_constituents, ptd, width
CORR = ["mass", "sdmass", "width", "tau2", "tau21", "tau32", "n_constituents", "ptd"]
PAIRS = [("tau21", ["mass", "n_constituents"]), ("tau32", ["mass", "n_constituents"]),
         ("efp", ["mass", "n_constituents"]), ("n_constituents", ["mass"]), ("mass", ["n_constituents"])]
ALPHAS = (1e-2, 1e-1, 1, 10, 100, 1000)


def read_block(files, first, n, model, args):
    """concept_erasure.read_block for cls_blocks.1, plus tau2."""
    for f in files:
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=False)
        if model is None:  # --only-corr: concepts only
            logits, acts = np.zeros((len(d["label"]), 10)), {HOOK: None}
        else:
            feats, vecs, mask = inputs.build_inputs(d["p4"], d["mask"], "kin", jet=d["jet"])
            logits, acts = run(model, feats, vecs, mask, record=[HOOK], batch_size=args.batch_size,
                               device=args.device, pool_particles=False)
        obs = observables.basic(d["p4"], d["mask"], d["jet"])
        efp, _ = observables.efps(d["p4"], d["mask"], dmax=5, n_jobs=args.n_jobs)
        conc = {k: obs[k] for k in SCALARS + ["tau2"]}
        conc.update(efp=np.log(np.clip(efp, 1e-12, None)), label=d["label"])
        print(f"{Path(f).name} jets {first}-{first + len(d['label']) - 1}: accuracy "
              f"{(logits.argmax(1) == d['label']).mean():.4f}", flush=True)
        yield acts[HOOK], conc


def cv_ridge(X, Y, onehot, device, folds=5, seed=0):
    """5-fold ridge on standardised X; best alpha by mean R^2 (continuous) or argmax accuracy (one-hot)."""
    X = torch.from_numpy(X).to(device).double()
    Y = torch.from_numpy(np.asarray(Y, dtype=np.float64).reshape(len(X), -1)).to(device)
    X = (X - X.mean(0)) / X.std(0).clamp(min=1e-12)
    fold = torch.from_numpy(np.random.default_rng(seed).permutation(len(X)) % folds).to(device)
    pred = torch.zeros(len(ALPHAS), *Y.shape, dtype=torch.float64, device=device)
    for f in range(folds):
        tr, te = fold != f, fold == f
        A = X[tr].T @ X[tr]
        my = Y[tr].mean(0)
        B = X[tr].T @ (Y[tr] - my)
        mx = X[tr].mean(0)
        for i, a in enumerate(ALPHAS):
            W = torch.linalg.solve(A + a * torch.eye(len(A), device=device, dtype=A.dtype), B)
            pred[i, te] = (X[te] - mx) @ W + my
    if onehot:
        score = (pred.argmax(-1) == Y.argmax(-1)).double().mean(-1)
    else:
        score = (1 - ((Y - pred) ** 2).sum(1) / ((Y - Y.mean(0)) ** 2).sum(0)).mean(-1)
    i = int(score.argmax())
    return float(score[i]), ALPHAS[i]


def efp_pc1(efp_fit):
    Z = (efp_fit - efp_fit.mean(0)) / efp_fit.std(0)
    _, _, vt = np.linalg.svd(Z[::4], full_matrices=False)
    v = vt[0] * np.sign(vt[0].sum())
    return v, efp_fit.mean(0), efp_fit.std(0)


class Ctx:
    def __init__(self, cache, labels, base, args, rng):
        self.cache, self.labels, self.base, self.args, self.rng = cache, labels, base, args, rng

    def loss(self, edit):
        pred = self.cache.logits(edit).argmax(1)
        return self.base["accuracy"] - float((pred == self.labels).mean()), \
            self.base["per_class"] - ce.class_accuracy(pred, self.labels)

    def probe(self, target, categorical, edit=None):
        x, t = self.cache.probe_rows(target, edit, seed=self.args.seed)
        s, chance = erasure.probe_score(x, t, categorical, seed=self.args.seed)
        return dict(score=s, chance=chance, categorical=categorical,
                    limit=chance + PROBE_TOL if categorical else PROBE_TOL,
                    complete=bool(s <= (chance + PROBE_TOL if categorical else PROBE_TOL)))


def null_losses(ctx, make_edit, n):
    tot, cls = [], []
    for _ in range(n):
        a, c = ctx.loss(make_edit())
        tot.append(a)
        cls.append(c)
    return np.array(tot), np.array(cls).reshape(-1, 10)


def pval(null, x):
    return float((1 + (null >= x).sum()) / (len(null) + 1)) if len(null) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--fit-first", type=int, default=20000)
    ap.add_argument("--fit-jets", type=int, default=4000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--nbins", type=int, default=20)
    ap.add_argument("--svd-tol", type=float, default=0.01)
    ap.add_argument("--n-null", type=int, default=999)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--only-corr", action="store_true", help="3a only (no ParT)")
    ap.add_argument("--skip-corr", action="store_true", help="3b-c only")
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    model = None if args.only_corr else load_part("kin", ROOT / "models", dev)
    files = sorted(args.files)

    X_fit, fit = [], []
    for a, c in read_block(files, args.fit_first, args.fit_jets, model, args):
        X_fit.append(None if a is None else a.astype(np.float64))
        fit.append(c)
    fit = {k: np.concatenate([c[k] for c in fit]) for k in fit[0]}
    if not args.skip_corr:
        corr(fit, out, args, dev)
    if args.only_corr:
        print(f"done in {time.time() - t0:.0f} s")
        return
    X_fit = np.concatenate(X_fit)
    edges = {k: erasure.quantile_edges(fit[k], args.nbins) for k in CORR}
    ev_acts, ev = [], []
    for a, c in read_block(files, args.eval_first, args.eval_jets, model, args):
        ev_acts.append(a)
        ev.append(c)
    ev = {k: np.concatenate([c[k] for c in ev]) for k in ev[0]}
    labels = ev["label"]
    print(f"fit {len(X_fit)} / eval {len(labels)} jets ({time.time() - t0:.0f} s)", flush=True)
    erase(X_fit, fit, ev, ev_acts, labels, edges, model, out, args, dev)
    print(f"done in {time.time() - t0:.0f} s")


def corr(fit, out, args, dev):
    # --- 3a ---
    v, mu, sd = efp_pc1(fit["efp"])
    cols = {k: fit[k] for k in CORR}
    cols["efp_pc1"] = ((fit["efp"] - mu) / sd) @ v
    names = list(cols)
    rho = spearmanr(np.column_stack([cols[k] for k in names])).statistic
    with open(out / "concept_corr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["concept"] + names)
        for i, n in enumerate(names):
            w.writerow([n] + [f"{x:.6f}" for x in rho[i]])
    edges = {k: erasure.quantile_edges(fit[k], args.nbins) for k in CORR}
    span = []
    for k in CORR:
        r2, a1 = cv_ridge(fit["efp"], fit[k], False, dev)
        acc, a2 = cv_ridge(fit["efp"], erasure.one_hot_bins(fit[k], edges[k]), True, dev)
        span.append(dict(scalar=k, ridge_r2=r2, alpha_r2=a1, onehot_accuracy=acc, alpha_onehot=a2,
                         n_bins=len(edges[k]) + 1, chance=float(np.bincount(np.searchsorted(edges[k], fit[k], side="right")).max() / len(fit[k]))))
        print(f"3a {k:15s} EFP ridge R^2 {r2:.4f}  one-hot accuracy {acc:.4f}", flush=True)
    with open(out / "efp_span.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(span[0]))
        w.writeheader()
        w.writerows(span)


def erase(X_fit, fit, ev, ev_acts, labels, edges, model, out, args, dev):

    # --- erasure set-up ---
    moments = erasure.Moments(X_fit.shape[1])
    moments.add_rows(X_fit)
    wh = erasure.Whitener(moments.cov_xx())
    sampler = erasure.null_sampler(moments, wh)
    mask = np.ones((len(labels), 1), dtype=bool)
    cache = ce.HookCache(model, HOOK, np.concatenate(ev_acts), mask, dev, torch.float32)
    base = ce.metrics(cache.logits(), labels)
    ctx = Ctx(cache, labels, base, args, np.random.default_rng(args.seed))
    print(f"base accuracy {base['accuracy']:.4f}, whitened rank {wh.rank}", flush=True)

    def z_fit(name):
        return fit["efp"] if name == "efp" else erasure.one_hot_bins(fit[name], edges[name])

    def target(name):
        """(eval probe target, categorical)."""
        if name == "efp":
            return ev["efp"], False
        return np.searchsorted(edges[name], ev[name], side="right"), True

    # --- 3b ---
    rows = []
    for T, C in PAIRS:
        zC = np.column_stack([z_fit(c) for c in C])
        eC = erasure.leace(moments, zC, args.svd_tol, wh)
        eCT = erasure.leace(moments, np.column_stack([zC, z_fit(T)]), args.svd_tol, wh)
        lC, _ = ctx.loss(eC)
        lCT, _ = ctx.loss(eCT)
        inc = lCT - lC
        k = eCT.rank - eC.rank
        mC = erasure.Moments(X_fit.shape[1])
        mC.add_rows(eC(X_fit))
        whC = erasure.Whitener(mC.cov_xx())
        sC = erasure.null_sampler(mC, whC)

        def make(eC=eC, mC=mC, whC=whC, sC=sC, k=k):
            e = erasure.random_eraser(mC, k, ctx.rng, whC, sC)
            return lambda a: e(eC(a))

        null = null_losses(ctx, make, args.n_null)[0] - lC if k > 0 else np.array([])
        tg, cat = target(T)
        pr = dict(before=ctx.probe(tg, cat), after_C=ctx.probe(tg, cat, eC), after_CT=ctx.probe(tg, cat, eCT))
        rows.append(dict(target=T, conditioning="+".join(C), rank_C=int(eC.rank), rank_CT=int(eCT.rank), rank_increment=int(k),
                         loss_C=lC, loss_CT=lCT, increment=inc, null_mean=float(null.mean()) if len(null) else None,
                         null_q95=float(np.quantile(null, 0.95)) if len(null) else None,
                         null_max=float(null.max()) if len(null) else None, p=pval(null, inc),
                         probe_T_before=pr["before"]["score"], probe_T_after_C=pr["after_C"]["score"],
                         probe_T_after_CT=pr["after_CT"]["score"], probe_chance=pr["before"]["chance"],
                         probe_limit=pr["after_CT"]["limit"], complete=pr["after_CT"]["complete"]))
        print(f"3b {T} | {'+'.join(C)}: ranks {eC.rank} -> {eCT.rank}, loss {lC:.4f} -> {lCT:.4f}, increment "
              f"{inc:+.4f}, null mean {rows[-1]['null_mean']}, q95 {rows[-1]['null_q95']}, p {rows[-1]['p']}, probe "
              f"{pr['before']['score']:.3f} / {pr['after_C']['score']:.3f} / {pr['after_CT']['score']:.3f}", flush=True)
    rej = bh({r["target"]: r["p"] for r in rows if r["p"] is not None}, Q)
    for r in rows:
        r["bh_rejected"] = r["target"] in rej
        r["claimed"] = bool(r["bh_rejected"] and r["complete"])

    # secondary: residualised tau21
    def onehots(d):
        return np.column_stack([erasure.one_hot_bins(d["mass"], edges["mass"]),
                                erasure.one_hot_bins(d["n_constituents"], edges["n_constituents"])])
    coef, *_ = np.linalg.lstsq(onehots(fit), fit["tau21"], rcond=None)
    res_fit, res_ev = fit["tau21"] - onehots(fit) @ coef, ev["tau21"] - onehots(ev) @ coef
    e_res = erasure.quantile_edges(res_fit, args.nbins)
    er = erasure.leace(moments, erasure.one_hot_bins(res_fit, e_res), args.svd_tol, wh)
    lr, _ = ctx.loss(er)
    null = null_losses(ctx, lambda: erasure.random_eraser(moments, er.rank, ctx.rng, wh, sampler), args.n_null)[0]
    tg = np.searchsorted(e_res, res_ev, side="right")
    pb, pa = ctx.probe(tg, True), ctx.probe(tg, True, er)
    rows.append(dict(target="tau21_residual", conditioning="additive bin means (mass, n_constituents)", rank_C=0,
                     rank_CT=int(er.rank), rank_increment=int(er.rank), loss_C=0.0, loss_CT=lr, increment=lr,
                     null_mean=float(null.mean()), null_q95=float(np.quantile(null, 0.95)), null_max=float(null.max()),
                     p=pval(null, lr), probe_T_before=pb["score"], probe_T_after_C=None, probe_T_after_CT=pa["score"],
                     probe_chance=pb["chance"], probe_limit=pa["limit"], complete=pa["complete"],
                     bh_rejected=None, claimed=None,
                     residual_spearman_mass=float(spearmanr(res_fit, fit["mass"]).statistic),
                     residual_spearman_n_constituents=float(spearmanr(res_fit, fit["n_constituents"]).statistic),
                     residual_spearman_tau21=float(spearmanr(res_fit, fit["tau21"]).statistic)))
    print(f"3b tau21 residual: rank {er.rank}, loss {lr:.4f}, null mean {null.mean():.4f}, p {rows[-1]['p']}, "
          f"probe {pb['score']:.3f} -> {pa['score']:.3f} (chance {pb['chance']:.3f})", flush=True)
    with open(out / "conditional.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

    # --- 3c ---
    res = dict(hook=HOOK, base=ce.jsonable(base), whitened_rank=int(wh.rank), n_fit=int(len(X_fit)),
               n_eval=int(len(labels)), args=vars(args), concepts={})
    oh = {k: erasure.one_hot_bins(fit[k], edges[k]) for k in SCALARS}
    specs = {"known_all_binned": (SCALARS, []),
             "known_all_massbinned": (["mass", "sdmass"], [k for k in SCALARS if k not in ("mass", "sdmass")])}
    for name, (binned, cont) in specs.items():
        z = np.column_stack([fit["efp"]] + [oh[k] for k in binned] + [fit[k][:, None] for k in cont])
        e = erasure.leace(moments, z, args.svd_tol, wh)
        loss, cl = ctx.loss(e)
        erased = ce.metrics(cache.logits(e), labels)
        null, ncls = null_losses(ctx, lambda e=e: erasure.random_eraser(moments, e.rank, ctx.rng, wh, sampler), args.n_null)
        probes = {"efp": dict(before=ctx.probe(ev["efp"], False), after=ctx.probe(ev["efp"], False, e))}
        for k in binned:
            t = np.searchsorted(edges[k], ev[k], side="right")
            probes[k] = dict(before=ctx.probe(t, True), after=ctx.probe(t, True, e))
        for k in cont:
            probes[k] = dict(before=ctx.probe(ev[k][:, None], False), after=ctx.probe(ev[k][:, None], False, e))
        res["concepts"][name] = dict(
            z_columns=int(z.shape[1]), rank=int(e.rank), near_total_erasure=bool(e.rank > 100),
            erased=ce.jsonable(erased), accuracy_loss=loss, p_value=pval(null, loss),
            null=dict(mean=float(null.mean()), std=float(null.std()), q95=float(np.quantile(null, 0.95)),
                      max=float(null.max()), class_mean=ce.nan_to_none(ncls.mean(0))),
            class_loss=ce.nan_to_none(cl),
            p_value_class=[pval(ncls[:, c], cl[c]) if not np.isnan(cl[c]) else None for c in range(10)],
            probes=probes, all_complete=bool(all(p["after"]["complete"] for p in probes.values())))
        print(f"3c {name}: rank {e.rank} (z columns {z.shape[1]}), accuracy {erased['accuracy']:.4f}, loss {loss:+.4f}, "
              f"null mean {null.mean():.4f} q95 {np.quantile(null, 0.95):.4f}, p {pval(null, loss)}; probes after: "
              + ", ".join(f"{k} {p['after']['score']:.3f}" for k, p in probes.items()), flush=True)
    (out / "known_all_binned.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
