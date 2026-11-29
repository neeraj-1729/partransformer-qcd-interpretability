#!/usr/bin/env python3
"""Save per-particle residual activations of ParT_kin and its random-init control.

For each JetClass file, the first --jets-per-file jets are run through the
pretrained ParT_kin and the untrained one (--random-init seed); every real
particle of every jet becomes one row ("token"). Per variant and file, one
.npz holds, for the tokens,
    act/<hook>    (T, 128) float16, particle tokens after that block
    tok_jet       jet index within the file
    tok_slot      particle slot in the file (JetClass orders by pT)
    tok_rank      pT rank among the jet's particles (0 = hardest)
    tok_ptfrac, tok_dr, tok_deta, tok_dphi   pT / jet pT and the angles ParT sees
    tok_charge, tok_pid, tok_d0               for interpretation only (ParT_kin does not see them)
    tok_label     jet class
and, per jet, label, logits and n_particles. tok_pid: 0 charged hadron,
1 neutral hadron, 2 photon, 3 electron, 4 muon, -1 none of these.

Example:
    python3 scripts/extract_tokens.py data/jetclass/HToBB_120.root --jets-per-file 4000 \
        --record blocks.3 blocks.7 --device cuda -o runs/tokens
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402

PID = ["part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton", "part_isElectron", "part_isMuon"]


def token_metadata(d, mask, label):
    raw = inputs.raw_particle_vars(d["p4"], d["mask"], d["jet"])
    real = mask > 0
    jet, slot = np.nonzero(real)
    pt = np.hypot(d["p4"][:, 0], d["p4"][:, 1])
    rank = np.argsort(np.argsort(-np.where(real, pt, -1), axis=1, kind="stable"), axis=1)
    pid = np.full(real.shape, -1, dtype=np.int8)
    for i, b in enumerate(PID):
        pid[d["extra"][b] > 0] = i
    take = lambda a, t: a[jet, slot].astype(t)  # noqa: E731
    return dict(
        tok_jet=jet.astype(np.int32), tok_slot=slot.astype(np.int16), tok_rank=take(rank, np.int16),
        tok_ptfrac=take(pt / d["jet"]["pt"][:, None], np.float16), tok_dr=take(raw["part_deltaR"], np.float16),
        tok_deta=take(raw["part_deta"], np.float16), tok_dphi=take(raw["part_dphi"], np.float16),
        tok_charge=take(d["extra"]["part_charge"], np.int8), tok_pid=take(pid, np.int8),
        tok_d0=take(np.tanh(d["extra"]["part_d0val"]), np.float16), tok_label=label[jet].astype(np.int8),
    ), (jet, slot)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--jets-per-file", type=int, default=4000)
    ap.add_argument("--first-jet", type=int, default=0, help="skip this many jets at the start of each file")
    ap.add_argument("--variants", nargs="+", default=["kin", "kin_random"], choices=["kin", "kin_random"])
    ap.add_argument("--record", nargs="+", default=["blocks.3", "blocks.7"])
    ap.add_argument("--random-init", type=int, default=0, metavar="SEED", help="seed of the untrained control")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("-o", "--output-dir", required=True, help="writes <dir>/kin/<file>.npz and <dir>/kin_random/")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    models = {v: load_part("kin", root / "models", args.device,
                           random_init_seed=args.random_init if v == "kin_random" else None) for v in args.variants}
    for f in args.files:
        outs = {v: Path(args.output_dir) / v / (Path(f).stem + ".npz") for v in models}
        if all(o.exists() for o in outs.values()):
            print(f"skip {f}")
            continue
        d = read_jetclass(f, max_jets=args.jets_per_file, extra=True, first_jet=args.first_jet)
        feats, vecs, mask = inputs.build_inputs(d["p4"], d["mask"], "kin", jet=d["jet"])
        meta, (jet, slot) = token_metadata(d, mask[:, 0], d["label"])
        for v, model in models.items():
            logits, acts = run(model, feats, vecs, mask, record=args.record, batch_size=args.batch_size,
                               device=args.device, pool_particles=False)
            acc = (logits.argmax(1) == d["label"]).mean()
            print(f"{Path(f).name} {v}: {len(logits)} jets, {len(jet)} tokens, accuracy {acc:.4f}", flush=True)
            outs[v].parent.mkdir(parents=True, exist_ok=True)
            tmp = outs[v].with_name(f".{outs[v].stem}.tmp.npz")
            np.savez(tmp, label=d["label"].astype(np.int8), logits=logits.astype(np.float32),
                     n_particles=mask[:, 0].sum(1).astype(np.int16), source=Path(f).name, variant=v, first_jet=args.first_jet,
                     random_init=args.random_init if v == "kin_random" else -1,
                     **{"act/" + h: a[jet, slot].astype(np.float16) for h, a in acts.items()}, **meta)
            tmp.rename(outs[v])


if __name__ == "__main__":
    main()
