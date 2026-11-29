#!/usr/bin/env python3
"""Run a pretrained ParT on JetClass files; save logits, activations, observables.

Prints the classification accuracy so the inputs and weights can be checked
against the paper (ParT full: accuracy 0.861 on the JetClass test set,
arXiv:2202.03772, Table 1).

Example:
    python3 scripts/extract.py data/jetclass/*.root --variant full \
        --jets-per-file 20000 -o runs/full_val.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs, observables  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import hook_points, load_part, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--variant", default="kin", choices=["kin", "kinpid", "full"])
    ap.add_argument("--jets-per-file", type=int, default=10000)
    ap.add_argument("--record", nargs="*", default=None,
                    help="hook points to save (default: all; see jetsae.model.hook_points)")
    ap.add_argument("--efp-dmax", type=int, default=5)
    ap.add_argument("--random-init", type=int, default=None, metavar="SEED",
                    help="use an untrained ParT with this seed (null control)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-jobs", type=int, default=None,
                    help="worker processes for the EFPs (default: every core on the machine)")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    model = load_part(args.variant, root / "models", args.device, random_init_seed=args.random_init)
    record = args.record if args.record is not None else list(hook_points(model))

    chunks = []
    for f in args.files:
        d = read_jetclass(f, max_jets=args.jets_per_file, extra=args.variant != "kin")
        # File-level jet variables are used, as in training.
        feats, vecs, mask = inputs.build_inputs(d["p4"], d["mask"], args.variant, jet=d["jet"], extra=d.get("extra"))
        logits, acts = run(model, feats, vecs, mask, record=record, batch_size=args.batch_size, device=args.device)
        named = observables.basic(d["p4"], d["mask"], d["jet"], d.get("extra"))
        efp, specs = observables.efps(d["p4"], d["mask"], dmax=args.efp_dmax, n_jobs=args.n_jobs)
        acc = (logits.argmax(1) == d["label"]).mean()
        print(f"{Path(f).name}: {len(logits)} jets, accuracy {acc:.4f}", flush=True)
        chunks.append(dict(label=d["label"], logits=logits, efp=efp,
                           **{"act/" + k: v for k, v in acts.items()},
                           **{"obs/" + k: v for k, v in named.items()}))

    out = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    acc = (out["logits"].argmax(1) == out["label"]).mean()
    print(f"total: {len(out['label'])} jets, accuracy {acc:.4f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, efp_specs=specs, variant=args.variant,
                        random_init=-1 if args.random_init is None else args.random_init, **out)


if __name__ == "__main__":
    main()
