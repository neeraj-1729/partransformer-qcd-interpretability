#!/usr/bin/env python3
"""WP4 P4 (WP4_CONTROLS.md): fine-tuning ParT_kin without constituent masses.

Two runs from the public ParT_kin checkpoint on jets 25,000-44,999 of every file (never used
before), one epoch each, AdamW (lr 1e-4, torch default weight decay 0.01) with cosine decay to 0
over the epoch, batch 512, cross-entropy, the same shuffled order (seed 0) for both:
  (i) massless inputs (every constituent E = |p|, jetsae.masses "massless"),
  (ii) unmodified inputs (control, the same steps).
Inputs are rebuilt with jetsae.inputs and the constituent-sum axis (as WP3g). Evaluation on the
50k eval jets (24,000-24,999): each model, and the pretrained checkpoint, on both input types,
with the paired bootstrap of scripts/mass_removal.py (1,000 resamples of jetsae.irc). Information
content of the masses: acc(ii, unmodified) - acc(i, massless), with its CI and two-sided p.

Example:
    python3 scripts/wp4_finetune.py data/jetclass/*.root --device cuda -o runs/wp4/finetune.json
"""
import argparse
import json
import math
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
from jetsae import inputs, irc, masses  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402


def read(files, first, n):
    p4, mask, label = [], [], []
    for f in files:
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=False)
        p4.append(d["p4"])
        mask.append(d["mask"])
        label.append(d["label"])
    return np.concatenate(p4), np.concatenate(mask), np.concatenate(label)


def build(p4, mask, kind, chunk=50000):
    """Inputs (feats, vectors, mask) float32 for 'unmodified' or 'massless', built in chunks."""
    out = [[], [], []]
    for s in range(0, len(p4), chunk):
        q = p4[s:s + chunk] if kind == "unmodified" else masses.with_mass(p4[s:s + chunk], mask[s:s + chunk], 0.0)
        for i, a in enumerate(inputs.build_inputs(q, mask[s:s + chunk], "kin")):
            out[i].append(a)
    return [np.concatenate(o) for o in out]


def finetune(inp, label, args, log):
    dev = args.device
    torch.manual_seed(args.seed)
    model = load_part("kin", ROOT / "models", dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    N = len(label)
    order = np.random.default_rng(args.seed).permutation(N)
    steps = math.ceil(N / args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    lossf = torch.nn.CrossEntropyLoss()
    f, v, m = inp
    t0, tot, n = time.time(), 0.0, 0
    for k in range(steps):
        idx = np.sort(order[k * args.batch_size:(k + 1) * args.batch_size])
        p = int(m[idx, 0].sum(1).max())
        x, vv, mm = (torch.from_numpy(a[idx][..., :p]).to(dev) for a in (f, v, m))
        y = torch.from_numpy(label[idx].astype(np.int64)).to(dev)
        loss = lossf(model(x, v=vv, mask=mm), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += float(loss.detach()) * len(idx)
        n += len(idx)
        if (k + 1) % 200 == 0 or k + 1 == steps:
            log(f"  step {k + 1}/{steps} loss {tot / n:.4f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f} s)")
            tot, n = 0.0, 0
    model.eval()
    return model, dict(steps=steps, train_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--train-first", type=int, default=25000)
    ap.add_argument("--train-jets", type=int, default=20000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    if args.train_first < args.eval_first + args.eval_jets and args.eval_first < args.train_first + args.train_jets:
        sys.exit("training and evaluation ranges overlap")
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    files = sorted(args.files)
    ev_p4, ev_mask, ev_label = read(files, args.eval_first, args.eval_jets)
    ev_inp = {k: build(ev_p4, ev_mask, k) for k in ("unmodified", "massless")}
    counts = irc.bootstrap_counts(len(ev_label), args.n_boot, args.boot_seed).astype(np.float64)
    tr_p4, tr_mask, tr_label = read(files, args.train_first, args.train_jets)
    log(f"{len(tr_label)} training jets, {len(ev_label)} eval jets")

    def evaluate(model):
        out = {}
        for k, (f, v, m) in ev_inp.items():
            logits, _ = run(model, f, v, m, batch_size=args.batch_size, device=args.device)
            out[k] = logits.astype(np.float64)
        return out

    logits = {"pretrained": evaluate(load_part("kin", ROOT / "models", args.device))}
    info = {}
    for name, kind in (("finetuned_massless", "massless"), ("finetuned_unmodified", "unmodified")):
        inp = build(tr_p4, tr_mask, kind)
        log(f"fine-tuning on {kind} inputs")
        model, info[name] = finetune(inp, tr_label, args, log)
        del inp
        logits[name] = evaluate(model)
        del model
        torch.cuda.empty_cache() if args.device.startswith("cuda") else None

    res = dict(n_train=int(len(tr_label)), n_eval=int(len(ev_label)), args=vars(args), training=info, accuracy={})
    draws = {}
    for model_name, d in logits.items():
        for kind, lo in d.items():
            pt, dr = mr.summarise(lo, ev_label, counts)
            draws[(model_name, kind)] = dr["accuracy"]
            res["accuracy"][f"{model_name}__on_{kind}"] = dict(
                accuracy=mr.with_ci(pt["accuracy"], dr["accuracy"]), auc_macro_ovr=mr.with_ci(pt["auc"], dr["auc"]),
                recall=dict(zip(mr.CLASSES, mr.with_ci(pt["recall"], dr["recall"]))))
            log(f"{model_name:22s} on {kind:10s}: accuracy {pt['accuracy']:.4f}")

    def diff(a, b):
        da = res["accuracy"][f"{a[0]}__on_{a[1]}"]["accuracy"]["value"] - res["accuracy"][f"{b[0]}__on_{b[1]}"]["accuracy"]["value"]
        dd = draws[a] - draws[b]
        lo, hi = bs.ci(dd)
        return dict(value=float(da), ci=[float(lo), float(hi)], p=float(bs.two_sided_p(dd)))

    res["information_content_of_masses"] = diff(("finetuned_unmodified", "unmodified"), ("finetuned_massless", "massless"))
    res["differences"] = {
        "pretrained_unmodified_minus_pretrained_massless": diff(("pretrained", "unmodified"), ("pretrained", "massless")),
        "finetuned_massless_on_massless_minus_pretrained_on_massless": diff(("finetuned_massless", "massless"), ("pretrained", "massless")),
        "finetuned_unmodified_on_unmodified_minus_pretrained_on_unmodified": diff(("finetuned_unmodified", "unmodified"), ("pretrained", "unmodified")),
        "finetuned_massless_on_unmodified_minus_on_massless": diff(("finetuned_massless", "unmodified"), ("finetuned_massless", "massless")),
        "finetuned_unmodified_on_massless_minus_on_unmodified": diff(("finetuned_unmodified", "massless"), ("finetuned_unmodified", "unmodified")),
    }
    log("information content: " + json.dumps(res["information_content_of_masses"]))
    for k, v in res["differences"].items():
        log(f"{k}: {v}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
