#!/usr/bin/env python3
"""Build the latent atlas: match SAE latents to observables, measure IRC response.

For every latent active on enough held-out jets this writes one CSV row with
its best-matching named observable, how much of it the EFP basis explains,
and (with --irc, kin model only) its response to collinear splitting and soft
emission as the perturbation goes to zero.

Example:
    python3 scripts/analyze.py runs/sae_kin_norm.pt --irc data/jetclass/*.root \
        --irc-jets 2000 -o runs/atlas_kin_norm.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs, irc  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.match import match_latents  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402
from jetsae.sae import TopKSAE, encode_numpy  # noqa: E402

SOFT = (1e-2, 1e-3, 1e-4)
SPLIT_ANGLE = (1e-1, 1e-2, 0.0)


def load_sae(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"])
    sae.load_state_dict(ck["state_dict"])
    sae.norm_mean, sae.norm_scale = ck["norm_mean"], ck["norm_scale"]
    return sae.eval(), ck


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sae")
    ap.add_argument("--min-active", type=float, default=0.005)
    ap.add_argument("--max-latents", type=int, default=None)
    ap.add_argument("--irc", nargs="*", default=None, help="JetClass files for the IRC tests")
    ap.add_argument("--irc-jets", type=int, default=1000, help="jets per file for the IRC tests")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    sae, ck = load_sae(args.sae)
    files = [np.load(f) for f in ck["sources"]]
    cat = lambda key: np.concatenate([f[key] for f in files])  # noqa: E731
    held = ~ck["is_train"]
    channels = ck.get("channels")
    pick = (lambda a: a) if channels is None else (lambda a: a[:, channels])  # noqa: E731
    z = encode_numpy(sae, pick(cat("act/" + ck["hook"]))[held].astype(np.float32))
    named = {k[4:]: cat(k)[held] for k in files[0].files if k.startswith("obs/")}
    rows = match_latents(z, named, cat("efp")[held], args.min_active, args.max_latents)

    if args.irc is not None:
        variant = str(files[0]["variant"])
        if int(files[0]["random_init"]) >= 0:
            sys.exit("IRC tests are only wired up for the pretrained model")
        if variant != "kin":
            sys.exit("IRC tests need the kin model: perturbed particles have no PID / track features")
        model = load_part("kin", Path(__file__).resolve().parent.parent / "models", args.device)
        jets = [read_jetclass(f, max_jets=args.irc_jets, extra=False) for f in args.irc]
        p4 = np.concatenate([j["p4"] for j in jets])
        mask = np.concatenate([j["mask"] for j in jets])

        def latents(p4_, mask_):
            # Jet axis from constituents on both sides of every comparison.
            _, acts = run(model, *inputs.build_inputs(p4_, mask_, "kin"), record=[ck["hook"]], device=args.device)
            return encode_numpy(sae, pick(acts[ck["hook"]]))

        ref = latents(p4, mask)
        scale = np.maximum(ref.std(0), 1e-6)
        rng = np.random.default_rng(0)
        resp = {}
        for eps in SOFT:
            p, m, ok = irc.soft_emission(p4, mask, energy_fraction=eps, rng=rng)
            resp[f"soft_{eps:g}"] = np.abs(latents(p, m) - ref)[ok].mean(0) / scale
        for ang in SPLIT_ANGLE:
            p, m, ok = irc.collinear_split(p4, mask, z=0.5, angle=ang)
            resp[f"split_{ang:g}"] = np.abs(latents(p, m) - ref)[ok].mean(0) / scale
        for r in rows:
            for k, v in resp.items():
                r[k] = float(v[r["latent"]])

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} latents -> {args.output}")


if __name__ == "__main__":
    main()
