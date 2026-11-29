#!/usr/bin/env python3
"""Concept-level causal test: erase a physics concept from ParT and measure the damage.

Pass 1 (fit jets) streams ParT activations at each hook and accumulates the
moments LEACE needs (per-jet sums for particle tokens, so no tokens are
stored), together with each jet's concepts. Pass 2 (held-out eval jets)
caches the hook activations, applies each concept's eraser, finishes the
forward pass from the hook (`jetsae.model.forward_from`) and compares the
accuracy loss with --n-null erasers of random subspaces of the same rank in
the same whitened coordinates, drawn from the between-jet covariance
(`jetsae.erasure.random_eraser`). Fit and eval jets come from disjoint ranges
of every file.

Concepts:
- scalars (one-hot of --nbins equal-population bins over the fit jets, so
  non-monotonic use such as a mass window is erased too): mass, sdmass,
  tau21, tau32, n_constituents, ptd, width;
- efp: log EFPs up to degree --efp-dmax (continuous);
- known_all: efp plus the raw scalars (continuous);
- controls: label (true class, one-hot; positive control, erasing it must
  destroy the classifier), jet_eta (encoded through particle energies but
  expected irrelevant) and jet_phi (ParT_kin inputs are phi-invariant, so it
  should be absent).

Per hook and concept the output records the erased rank, overall and
per-class accuracy and macro one-vs-rest AUC before and after, the null
distribution of the accuracy loss, the one-sided p-value
(1 + #{null loss >= loss}) / (n_null + 1), and a linear probe for the concept
on held-out activations before and after erasure.

Example:
    python3 scripts/concept_erasure.py data/jetclass/*.root --device cuda \
        --n-jobs $SLURM_CPUS_PER_TASK -o runs/erasure
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import erasure, inputs, observables  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import forward_from, load_part, run  # noqa: E402

SCALARS = ["mass", "sdmass", "tau21", "tau32", "n_constituents", "ptd", "width"]
CONTROLS = ["label", "jet_eta", "jet_phi"]


def read_block(files, first, n, variant, model, hooks, args):
    """Yield per-file dicts with activations, mask, labels and per-jet concept inputs."""
    for f in files:
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=variant != "kin")
        feats, vecs, mask = inputs.build_inputs(d["p4"], d["mask"], variant, jet=d["jet"], extra=d.get("extra"))
        logits, acts = run(model, feats, vecs, mask, record=hooks, batch_size=args.batch_size,
                           device=args.device, pool_particles=False)
        obs = observables.basic(d["p4"], d["mask"], d["jet"], d.get("extra"))
        efp, _ = observables.efps(d["p4"], d["mask"], dmax=args.efp_dmax, n_jobs=args.n_jobs)
        conc = {k: obs[k] for k in SCALARS}
        conc.update(efp=np.log(np.clip(efp, 1e-12, None)), label=d["label"],
                    jet_eta=d["jet"]["eta"], jet_phi=d["jet"]["phi"])
        print(f"{Path(f).name} jets {first}-{first + len(d['label']) - 1}: accuracy "
              f"{(logits.argmax(1) == d['label']).mean():.4f}", flush=True)
        yield acts, d["mask"] > 0, conc, logits


def concept_matrix(name, conc, edges):
    """(z for LEACE, probe target, categorical?) for one concept on a set of jets."""
    if name == "label":
        return np.eye(10)[conc["label"]], conc["label"], True
    if name == "efp":
        return conc["efp"], conc["efp"], False
    if name == "known_all":
        z = np.column_stack([conc["efp"]] + [conc[k] for k in SCALARS])
        return z, z, False
    bins = np.searchsorted(edges[name], conc[name], side="right")
    return erasure.one_hot_bins(conc[name], edges[name]), bins, True


def class_accuracy(pred, labels):
    """Per-class accuracy (recall); NaN for classes absent from `labels`."""
    return np.array([(pred[labels == c] == c).mean() if (labels == c).any() else np.nan for c in range(10)])


def metrics(logits, labels):
    from sklearn.metrics import roc_auc_score

    pred = logits.argmax(1)
    p = torch.softmax(torch.from_numpy(logits).double(), 1).numpy()
    present = [c for c in range(10) if (labels == c).any()]
    auc = np.mean([roc_auc_score(labels == c, p[:, c]) for c in present])
    return dict(accuracy=float((pred == labels).mean()), per_class=class_accuracy(pred, labels),
                auc_macro_ovr=float(auc))


def nan_to_none(a):
    return [None if np.isnan(v) else float(v) for v in a]


def jsonable(m):
    return dict(m, per_class=nan_to_none(m["per_class"]))


class HookCache:
    """Held-out activations of one hook on the device, and logits from them under an edit."""

    def __init__(self, model, hook, acts, mask, device, token_dtype):
        self.model, self.hook, self.device = model, hook, device
        self.tokens = acts.ndim == 3
        if self.tokens:
            p = int(mask.sum(1).max())  # trim padding beyond the longest jet
            self.acts = torch.from_numpy(acts[:, :p]).to(device, token_dtype)
            self.pad = torch.from_numpy(~mask[:, :p]).to(device)
        else:
            self.acts, self.pad = torch.from_numpy(acts).to(device), None

    @torch.no_grad()
    def logits(self, edit=None, batch=4096):
        out = []
        for s in range(0, len(self.acts), batch):
            a = self.acts[s:s + batch]
            if edit is not None:
                a = edit(a)
            pad = None if self.pad is None else self.pad[s:s + batch]
            out.append(forward_from(self.model, self.hook, a, pad).cpu())
        return torch.cat(out).numpy()

    def probe_rows(self, target, edit=None, max_rows=50000, seed=0):
        """Rows for a linear probe: jets, or a sample of real tokens labelled by their jet."""
        rng = np.random.default_rng(seed)
        if not self.tokens:
            x = self.acts if edit is None else edit(self.acts)
            return x.float().cpu().numpy(), target
        real = (~self.pad).nonzero().cpu().numpy()
        pick = real[rng.permutation(len(real))[:max_rows]]
        idx = torch.from_numpy(pick).to(self.device)
        x = self.acts[idx[:, 0], idx[:, 1]]
        x = x if edit is None else edit(x)
        return x.float().cpu().numpy(), np.asarray(target)[pick[:, 0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--variant", default="kin", choices=["kin", "kinpid", "full"])
    ap.add_argument("--hooks", nargs="+", default=["cls_blocks.1", "blocks.7"])
    ap.add_argument("--concepts", nargs="+", default=SCALARS + ["efp", "known_all"] + CONTROLS)
    ap.add_argument("--fit-first", type=int, default=20000, help="first fit jet in each file")
    ap.add_argument("--fit-jets", type=int, default=4000, help="fit jets per file")
    ap.add_argument("--eval-first", type=int, default=24000, help="first held-out jet in each file")
    ap.add_argument("--eval-jets", type=int, default=1000, help="held-out jets per file")
    ap.add_argument("--nbins", type=int, default=20)
    ap.add_argument("--svd-tol", type=float, default=0.01)
    ap.add_argument("--n-null", type=int, default=999)
    ap.add_argument("--efp-dmax", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--token-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()
    if args.fit_first < args.eval_first + args.eval_jets and args.eval_first < args.fit_first + args.fit_jets:
        sys.exit("fit and eval jet ranges overlap")

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    model = load_part(args.variant, root / "models", args.device)
    files = sorted(args.files)

    # Pass 1: moments and fit-jet concepts.
    moments = {h: erasure.Moments(128) for h in args.hooks}
    fit = []
    for acts, mask, conc, _ in read_block(files, args.fit_first, args.fit_jets, args.variant, model, args.hooks, args):
        for h in args.hooks:
            a = acts[h]
            if a.ndim == 3:
                x = a[mask].astype(np.float64)
                sums = (a * mask[..., None]).sum(1)
                moments[h].add_groups(sums, mask.sum(1), x.T @ x)
            else:
                moments[h].add_rows(a)
        fit.append(conc)
    fit = {k: np.concatenate([c[k] for c in fit]) for k in fit[0]}
    edges = {k: erasure.quantile_edges(fit[k], args.nbins) for k in SCALARS + ["jet_eta", "jet_phi"]}
    print(f"fit pass done: {len(fit['label'])} jets, {time.time() - t0:.0f} s", flush=True)

    # Pass 2: cache held-out activations.
    ev_acts, ev_mask, ev = {h: [] for h in args.hooks}, [], []
    for acts, mask, conc, _ in read_block(files, args.eval_first, args.eval_jets, args.variant, model, args.hooks, args):
        for h in args.hooks:
            ev_acts[h].append(acts[h].astype(np.float16) if acts[h].ndim == 3 and args.token_dtype == "float16"
                              else acts[h])
        ev_mask.append(mask)
        ev.append(conc)
    ev = {k: np.concatenate([c[k] for c in ev]) for k in ev[0]}
    ev_mask = np.concatenate(ev_mask)
    labels = ev["label"]
    print(f"eval pass done: {len(labels)} jets, {time.time() - t0:.0f} s", flush=True)

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for h in args.hooks:
        cache = HookCache(model, h, np.concatenate(ev_acts[h]), ev_mask, args.device, getattr(torch, args.token_dtype))
        ev_acts[h] = None
        whitener = erasure.Whitener(moments[h].cov_xx())
        sampler = erasure.null_sampler(moments[h], whitener)
        base = metrics(cache.logits(), labels)
        result = dict(hook=h, variant=args.variant, n_fit_jets=int(len(fit["label"])), n_eval_jets=int(len(labels)),
                      n_fit_rows=int(moments[h].n), whitened_rank=whitener.rank, base=jsonable(base), args=vars(args),
                      concepts={})
        print(f"[{h}] base accuracy {base['accuracy']:.4f}, AUC {base['auc_macro_ovr']:.4f}, "
              f"whitened rank {whitener.rank}", flush=True)
        for name in args.concepts:
            z_fit, _, _ = concept_matrix(name, fit, edges)
            _, target, categorical = concept_matrix(name, ev, edges)
            eraser = erasure.leace(moments[h], z_fit, args.svd_tol, whitener)
            erased = metrics(cache.logits(eraser), labels)
            loss = base["accuracy"] - erased["accuracy"]
            null_loss, null_class = [], []
            if eraser.rank:
                for _ in range(args.n_null):
                    e = erasure.random_eraser(moments[h], eraser.rank, rng, whitener, sampler)
                    pred = cache.logits(e).argmax(1)
                    null_loss.append(base["accuracy"] - float((pred == labels).mean()))
                    null_class.append(base["per_class"] - class_accuracy(pred, labels))
            null_loss, null_class = np.array(null_loss), np.array(null_class).reshape(-1, 10)
            class_loss = base["per_class"] - erased["per_class"]
            p = float((1 + (null_loss >= loss).sum()) / (len(null_loss) + 1)) if len(null_loss) else None
            p_class = [float((1 + (null_class[:, c] >= class_loss[c]).sum()) / (len(null_class) + 1))
                       if len(null_class) and not np.isnan(class_loss[c]) else None for c in range(10)]
            xb, tb = cache.probe_rows(target, seed=args.seed)
            xa, ta = cache.probe_rows(target, eraser, seed=args.seed)
            probe_before = erasure.probe_score(xb, tb, categorical, seed=args.seed)
            probe_after = erasure.probe_score(xa, ta, categorical, seed=args.seed)
            result["concepts"][name] = dict(
                rank=int(eraser.rank), erased=jsonable(erased), accuracy_loss=loss, class_loss=nan_to_none(class_loss),
                p_value=p, p_value_class=p_class,
                null=dict(mean=float(null_loss.mean()) if len(null_loss) else None,
                          std=float(null_loss.std()) if len(null_loss) else None,
                          q95=float(np.quantile(null_loss, 0.95)) if len(null_loss) else None,
                          max=float(null_loss.max()) if len(null_loss) else None,
                          class_mean=nan_to_none(null_class.mean(0)) if len(null_class) else None),
                probe=dict(categorical=categorical, before=probe_before[0], after=probe_after[0],
                           chance=probe_before[1]))
            print(f"[{h}] {name:15s} rank {eraser.rank:3d}  acc loss {loss:+.4f}  null mean "
                  f"{result['concepts'][name]['null']['mean']}  p {p}  probe {probe_before[0]:.3f} -> "
                  f"{probe_after[0]:.3f} (chance {probe_before[1]:.3f})", flush=True)
        tmp = out_dir / f"{h}.tmp.json"
        tmp.write_text(json.dumps(result, indent=1))
        os.replace(tmp, out_dir / f"{h}.json")
        del cache
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
