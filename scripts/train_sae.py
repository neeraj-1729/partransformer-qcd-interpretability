#!/usr/bin/env python3
"""Train top-k SAEs on one hook point of extract.py or extract_tokens.py outputs.

Several output files (e.g. one per JetClass file) are concatenated. Inputs
from extract_tokens.py hold one row per particle; the held-out set is then a
set of jets, so no jet has tokens on both sides.

Several --latents / --k / --seed values train every combination on the same
data; -o is then a directory and each SAE is written to
{prefix}_L{latents}_k{k}_s{seed}.pt there, skipping files that exist.
Known issue: on CUDA, allocated memory grows by about the size of the
training data per config in this mode (cause not found yet), so the SLURM
scripts run one config per process.

Example:
    python3 scripts/train_sae.py runs/full/*.npz --hook norm \
        --latents 1024 --k 16 --epochs 50 --device cuda -o runs/sae_full_norm.pt
"""
import argparse
import gc
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae.model import live_norm_channels  # noqa: E402
from jetsae.sae import heldout_stats, train_sae  # noqa: E402


def load(sources, hook, dtype=np.float32):
    """Activations (N, d) as dtype and, for per-particle inputs, each row's global jet index."""
    acts, jets, offset = [], [], 0
    for f in sources:
        d = np.load(f)
        acts.append(d["act/" + hook].astype(dtype))
        if "tok_jet" in d:
            jets.append(d["tok_jet"].astype(np.int64) + offset)
            offset += len(d["label"])
    return np.concatenate(acts), (np.concatenate(jets) if jets else None), offset


def shuffle_dims(acts, seed):
    """Permute each column independently across rows (the shuffled-activation control)."""
    rng = np.random.default_rng(seed)
    return np.stack([a[rng.permutation(len(a))] for a in acts.T], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("activations", nargs="+")
    ap.add_argument("--hook", default="norm")
    ap.add_argument("--latents", type=int, nargs="+", default=[1024])
    ap.add_argument("--k", type=int, nargs="+", default=[16])
    ap.add_argument("--seed", type=int, nargs="+", default=[0], help="SAE initialisation and batch order")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--recipe", default="default", choices=["default", "gao"],
                    help="gao: Gao et al.'s training recipe (DECISIONS.md, 2026-10-28); sets lr, aux-k and init")
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of jets kept out of training")
    ap.add_argument("--extra-train", nargs="+", default=[], metavar="FILE",
                    help="per-particle files whose tokens are all added to training (the held-out split, over the "
                         "main inputs only, is unchanged)")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="train / held-out split; kept fixed so every SAE is scored on the same jets")
    ap.add_argument("--shuffle-dims", type=int, default=None, metavar="SEED",
                    help="null control: permute each dimension independently across rows (within the training and "
                         "the held-out rows separately)")
    ap.add_argument("--aux-k", default="0",
                    help="auxiliary-k loss against dead latents: number of dead latents used, 'auto' = d_in // 2 "
                         "(Gao et al.), 0 = off")
    ap.add_argument("--aux-alpha", type=float, default=1 / 32, help="weight of the auxiliary-k loss")
    ap.add_argument("--resample-every", type=int, default=0, metavar="EPOCHS",
                    help="resample dead latents every this many epochs (0 = off)")
    ap.add_argument("--resample-until", type=int, default=0, metavar="EPOCH", help="last epoch that resamples")
    ap.add_argument("--live-gain", type=float, default=None, metavar="MIN_GAIN",
                    help="hook norm only: keep the LayerNorm channels with |gain| > MIN_GAIN")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prefix", default=None, help="file name prefix when -o is a directory")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    sources = sorted(args.activations)
    acts, tok_jet, n_jets = load(sources, args.hook)
    channels = None
    if args.live_gain is not None:
        meta = np.load(sources[0])
        if args.hook != "norm" or int(meta["random_init"]) >= 0:
            sys.exit("--live-gain needs hook norm of a pretrained model")
        channels = live_norm_channels(str(meta["variant"]), Path(__file__).resolve().parent.parent / "models",
                                      args.live_gain)
        acts = acts[:, channels]
        print(f"live LayerNorm channels (|gain| > {args.live_gain:g}): {len(channels)}")
    rng = np.random.default_rng(args.split_seed)
    if tok_jet is None:
        is_train = rng.random(len(acts)) >= args.holdout
        is_train_rows = is_train
    else:
        is_train = rng.random(n_jets) >= args.holdout  # per jet
        is_train_rows = is_train[tok_jet]
        print(f"{len(acts)} tokens from {n_jets} jets; held out {(~is_train).sum()} jets, "
              f"{(~is_train_rows).sum()} tokens")
    train, held = acts[is_train_rows], acts[~is_train_rows]
    del acts
    if args.extra_train:
        # Kept as float16 (the stored dtype, so exact) to fit host memory; train_sae normalises in chunks.
        extra, _, n_extra = load(sorted(args.extra_train), args.hook, np.float16)
        train = np.concatenate([train.astype(np.float16), extra])
        del extra
        print(f"extra training data: {len(train) - is_train_rows.sum()} tokens from {n_extra} jets "
              f"({len(args.extra_train)} files); {len(train)} training tokens")
    if args.shuffle_dims is not None:
        train, held = shuffle_dims(train, args.shuffle_dims), shuffle_dims(held, args.shuffle_dims + 1)
        print(f"shuffled-activation control, seed {args.shuffle_dims}")

    configs = list(itertools.product(args.latents, args.k, args.seed))
    out_dir = Path(args.output) if len(configs) > 1 or args.prefix else None
    for n_latents, k, seed in configs:
        out = out_dir / f"{args.prefix}_L{n_latents}_k{k}_s{seed}.pt" if out_dir else Path(args.output)
        if out_dir and out.exists():
            print(f"skip {out}")
            continue
        aux_k = train.shape[1] // 2 if args.aux_k == "auto" else int(args.aux_k)
        opts = dict(lr=args.lr, aux_k=aux_k, aux_alpha=args.aux_alpha)
        if args.recipe == "gao":
            opts = dict(lr=1e-4 * (32768 / n_latents) ** 0.5, aux_k=train.shape[1] // 2, aux_alpha=1 / 32,
                        dead_after=10_000_000, aux_relu=True, grad_project=True, adam_eps=6.25e-10,
                        init_from_data=True)
        print(f"== {out.name}: recipe {args.recipe}, " + ", ".join(f"{a} {b:g}" for a, b in opts.items()), flush=True)
        t0 = time.time()
        sae = train_sae(train, n_latents=n_latents, k=k, epochs=args.epochs, batch_size=args.batch_size,
                        device=args.device, seed=seed, resample_every=args.resample_every,
                        resample_until=args.resample_until, **opts)
        fvu, freq = heldout_stats(sae, held, device=args.device)
        print(f"held-out fraction of variance unexplained: {fvu:.4f}")
        print(f"held-out dead latents (never active): {(freq == 0).mean():.1%}")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.stem}.tmp.pt")
        torch.save(dict(state_dict=sae.state_dict(), d_in=train.shape[1], n_latents=n_latents, k=k,
                        norm_mean=sae.norm_mean, norm_scale=sae.norm_scale, hook=args.hook, channels=channels,
                        is_train=is_train, per_token=tok_jet is not None, heldout_fvu=fvu, heldout_freq=freq,
                        sources=sources, extra_train=sorted(args.extra_train), seed=seed, split_seed=args.split_seed, shuffle_dims=args.shuffle_dims,
                        recipe=args.recipe, epochs=args.epochs, aux_k=opts["aux_k"], aux_alpha=opts["aux_alpha"],
                        lr=opts["lr"], resample_every=args.resample_every, resample_until=args.resample_until),
                   tmp)
        tmp.rename(out)
        del sae
        gc.collect()
        mem = ""
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            mem = f", GPU memory still allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
        print(f"done {out} in {time.time() - t0:.0f} s{mem}", flush=True)


if __name__ == "__main__":
    main()
