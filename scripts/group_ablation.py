#!/usr/bin/env python3
"""Group ablation of SAE latents by best-aligned observable (WP3c, PLAN.md section 5).

For each kin SAE at blocks.7 in --configs (seed --sae-seed, default 0 = WP3c), latents are grouped by the best
observable recorded in runs/criteria (seed 0) or by scripts/seed_labels.py
(other seeds; WP3e), computed on other jets. Each group's decoded
contribution is subtracted from every particle token of the held-out jets, the rest
of ParT_kin is run, and the accuracy loss is compared with --n-null random groups of
the same size matched in decoded energy. Negative controls are the latents most
correlated with jet phi and jet eta; the positive control ablates every latent.

Matching jets (decoded energies, nuisance correlations): jets 20,000-20,999 of each
file. Held-out jets: 24,000-24,999. Neither was used to train these SAEs or to label
their latents. Writes one JSON per config; finished configs are skipped on resubmission.

Example:
    python3 scripts/group_ablation.py data/jetclass/*.root --device cuda -o runs/group_ablation
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import groups, inputs  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import forward_from, load_part, run  # noqa: E402
from jetsae.sae import TopKSAE  # noqa: E402

HOOK = "blocks.7"


def read_jets(files, first, n, model, args):
    """Padded hook activations (N, P, C), mask, labels and jet eta, phi of jets first..first+n-1 of each file."""
    acts, mask, label, eta, phi = [], [], [], [], []
    for f in files:
        d = read_jetclass(f, max_jets=n, first_jet=first, extra=False)
        feats, vecs, m = inputs.build_inputs(d["p4"], d["mask"], "kin", jet=d["jet"])
        _, a = run(model, feats, vecs, m, record=[HOOK], batch_size=args.batch_size, device=args.device,
                   pool_particles=False)
        acts.append(a[HOOK].astype(np.float32))
        mask.append(d["mask"] > 0)
        label.append(d["label"])
        eta.append(d["jet"]["eta"])
        phi.append(d["jet"]["phi"])
    mask = np.concatenate(mask)
    p = int(mask.sum(1).max())
    return dict(acts=np.concatenate(acts)[:, :p], mask=mask[:, :p], label=np.concatenate(label),
                eta=np.concatenate(eta), phi=np.concatenate(phi))


def load_sae(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"])
    sae.load_state_dict(ck["state_dict"])
    sae.norm_mean, sae.norm_scale = ck["norm_mean"], float(ck["norm_scale"])
    return sae.to(device).eval()


@torch.no_grad()
def encode(sae, tokens, device, batch=65536):
    """Sparse top-k codes (T, k) of real tokens, as in scripts/criteria.py."""
    mean = torch.from_numpy(np.asarray(sae.norm_mean, dtype=np.float32)).to(device)
    idx, val = [], []
    for s in range(0, len(tokens), batch):
        x = (torch.from_numpy(tokens[s:s + batch]).to(device) - mean) / sae.norm_scale
        top = torch.relu(sae.enc(x - sae.b_dec)).topk(sae.k, dim=-1)
        idx.append(top.indices)
        val.append(top.values)
    return torch.cat(idx), torch.cat(val)


def matching_stats(sae, jets, eligible, device):
    """Log10 decoded energy of every latent and |Spearman| of eligible per-jet sums with jet eta and phi."""
    idx, val = encode(sae, jets["acts"][jets["mask"]], device)
    L = sae.enc.out_features
    energy = torch.zeros(L, device=device, dtype=torch.float64)
    energy.index_add_(0, idx.reshape(-1), (sae.norm_scale * val.reshape(-1).double()) ** 2)
    energy = energy.cpu().numpy()
    log_energy = np.log10(np.clip(energy, max(energy.max(), 1e-30) * 1e-12, None))

    n_jets = len(jets["mask"])
    jet_of = torch.from_numpy(np.nonzero(jets["mask"])[0]).to(device).repeat_interleave(sae.k)
    keep = torch.from_numpy(np.isin(np.arange(L), eligible)).to(device)[idx.reshape(-1)]
    col = torch.full((L,), -1, device=device)
    col[torch.from_numpy(eligible).to(device)] = torch.arange(len(eligible), device=device)
    sums = torch.zeros(n_jets, len(eligible), device=device)
    sums.index_put_((jet_of[keep], col[idx.reshape(-1)[keep]]), val.reshape(-1)[keep], accumulate=True)
    sums = sums.cpu().numpy()

    def abs_rho(y):
        ry = rankdata(y)
        ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
        out = np.zeros(L)
        for j, latent in enumerate(eligible):
            r = rankdata(sums[:, j])
            r = r - r.mean()
            norm = np.linalg.norm(r)
            out[latent] = abs(float(r @ ry)) / norm if norm > 0 else 0.0
        return out

    return log_energy, abs_rho(jets["eta"]), abs_rho(jets["phi"])


class EvalSet:
    """Held-out hook activations on the device, and predictions after ablating a set of latents."""

    def __init__(self, model, jets, device, batch):
        self.model, self.device, self.batch = model, device, batch
        self.acts = torch.from_numpy(jets["acts"]).to(device)
        self.pad = torch.from_numpy(~jets["mask"]).to(device)
        self.offset = np.concatenate([[0], np.cumsum(jets["mask"].sum(1))])
        self.tokens = jets["acts"][jets["mask"]]

    def set_sae(self, sae):
        self.idx, self.val = encode(sae, self.tokens, self.device)
        self.dec = sae.dec.weight.detach().T
        self.scale, self.L = sae.norm_scale, sae.enc.out_features

    @torch.no_grad()
    def logits(self, latents=None):
        member = None
        if latents is not None:
            member = torch.zeros(self.L, dtype=torch.bool, device=self.device)
            member[torch.as_tensor(np.asarray(latents), device=self.device)] = True
        out = []
        for s in range(0, len(self.acts), self.batch):
            e = s + self.batch
            a, pad = self.acts[s:e], self.pad[s:e]
            if member is not None:
                t0, t1 = int(self.offset[s]), int(self.offset[min(e, len(self.acts))])
                a = a.clone()
                a[~pad] -= groups.group_delta(self.idx[t0:t1], self.val[t0:t1], member, self.dec, self.scale)
            out.append(forward_from(self.model, HOOK, a, pad))
        return torch.cat(out)


def read_labels(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["latent"]) for r in rows]), [r["best_observable"] for r in rows],
            np.array([float(r["best_spearman"]) for r in rows]))


def null_test(ev, members, pool, log_energy, t, base, loss, n_null, rng):
    """p-value, null summary and energy ratio of a group against matched random groups from `pool`."""
    energy = 10.0 ** log_energy
    null_loss, null_energy = [], []
    for _ in range(n_null):
        draw = groups.matched_null(members, pool, log_energy, rng)
        null_loss.append(base - float((ev.logits(draw).argmax(1) == t).float().mean()))
        null_energy.append(float(energy[draw].sum()))
    null_loss = np.array(null_loss)
    return dict(p_value=groups.perm_p(loss, null_loss),
                null=dict(mean=float(null_loss.mean()), std=float(null_loss.std()),
                          q95=float(np.quantile(null_loss, 0.95)), max=float(null_loss.max())),
                energy_ratio=float(energy[members].sum() / np.mean(null_energy)))


def test_group(ev, members, kind, eligible, aligned, log_energy, labels, base, base_logits, args, seed_name):
    t = torch.as_tensor(labels, device=ev.device)
    logits = ev.logits(members)
    pred = logits.argmax(1)
    loss = base - float((pred == t).float().mean())
    per_class = [base_cls - float((pred[t == c] == c).float().mean())
                 for c, base_cls in enumerate(float((base_logits.argmax(1)[t == c] == c).float().mean()) for c in range(10))]
    rng = np.random.default_rng([args.seed, zlib.crc32(seed_name.encode())])
    out = dict(kind=kind, size=len(members), latents=[int(i) for i in members], accuracy_after=base - loss,
               accuracy_loss=loss, class_loss=per_class,
               mean_abs_dlogit=float((logits - base_logits).abs().mean()),
               **null_test(ev, members, eligible, log_energy, t, base, loss, args.n_null, rng))
    if kind == "physics":
        # Exploratory, outside the registered rules: is the group's effect specific to its observable?
        pool = np.setdiff1d(aligned, members)
        extra = dict(pool_size=len(pool))
        if len(pool) >= len(members):
            rng2 = np.random.default_rng([args.seed, zlib.crc32(f"{seed_name}/aligned_other".encode())])
            extra.update(null_test(ev, members, pool, log_energy, t, base, loss, args.n_null, rng2))
        out["exploratory_aligned_null"] = extra
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--configs", nargs="+", default=["1024:8", "4096:16", "4096:32"])
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--criteria", default="runs/criteria", help="labels of seed 0 (criterion (b) CSVs)")
    ap.add_argument("--seed-labels", default="runs/group_ablation_seeds/labels",
                    help="labels of seeds other than 0 (scripts/seed_labels.py)")
    ap.add_argument("--sae-seed", type=int, default=0, help="SAE seed; 0 is the WP3c run (WP3e, PLAN.md)")
    ap.add_argument("--match-first", type=int, default=20000)
    ap.add_argument("--match-jets", type=int, default=1000)
    ap.add_argument("--eval-first", type=int, default=24000)
    ap.add_argument("--eval-jets", type=int, default=1000)
    ap.add_argument("--n-null", type=int, default=999)
    ap.add_argument("--seed", type=int, default=0, help="seed of the null draws")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=2048)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_part("kin", root / "models", args.device)
    files = sorted(args.files)
    match = read_jets(files, args.match_first, args.match_jets, model, args)
    held = read_jets(files, args.eval_first, args.eval_jets, model, args)
    labels = held["label"]
    ev = EvalSet(model, held, args.device, args.eval_batch)
    base_logits = ev.logits()
    t = torch.as_tensor(labels, device=args.device)
    base = float((base_logits.argmax(1) == t).float().mean())
    print(f"{len(match['label'])} matching and {len(labels)} held-out jets, base accuracy {base:.4f} "
          f"({time.time() - t0:.0f} s)", flush=True)

    for config in args.configs:
        L, k = map(int, config.split(":"))
        path = out_dir / f"{groups.result_name(L, k, args.sae_seed)}.json"
        if path.exists():
            print(f"skip L{L} k{k}: {path} exists", flush=True)
            continue
        t1 = time.time()
        sae = load_sae(Path(args.saes) / groups.sae_file(HOOK, L, k, args.sae_seed), args.device)
        ev.set_sae(sae)
        latents, observables, rho = read_labels(groups.labels_file(args.criteria, args.seed_labels, HOOK, L, k,
                                                                   args.sae_seed))
        eligible = np.sort(latents)
        phys = groups.physics_groups(latents, observables, rho)
        aligned = latents[rho >= groups.MIN_RHO]
        log_energy, rho_eta, rho_phi = matching_stats(sae, match, eligible, args.device)
        n_ctrl = groups.control_size(phys)
        free = np.setdiff1d(eligible, aligned)
        tests = [(n, g, "physics") for n, g in phys.items()]
        if n_ctrl:
            tests += [("control_jet_phi", groups.control_group(rho_phi, free, n_ctrl), "negative"),
                      ("control_jet_eta", groups.control_group(rho_eta, free, n_ctrl), "negative")]
        else:
            print(f"L{L} k{k}: no physics group has {groups.MIN_SIZE} latents, nothing to test", flush=True)
        everything = ev.logits(np.arange(L)).argmax(1)
        after = float((everything == t).float().mean())
        res = dict(hook=HOOK, latents=L, k=k, seed=args.sae_seed, n_eval_jets=len(labels),
                   n_match_jets=len(match["label"]),
                   n_null=args.n_null, n_eligible=len(eligible), base_accuracy=base,
                   positive_control=dict(accuracy_after=after, accuracy_loss=base - after), groups={}, args=vars(args))
        print(f"L{L} k{k}: {len(eligible)} eligible, {len(phys)} physics groups, control size {n_ctrl}, "
              f"ablating all latents leaves accuracy {after:.4f}", flush=True)
        for name, members, kind in tests:
            t2 = time.time()
            res["groups"][name] = g = test_group(ev, members, kind, eligible, aligned, log_energy, labels, base,
                                                 base_logits, args, groups.null_stream(L, k, name, args.sae_seed))
            print(f"L{L} k{k} {name:18s} size {g['size']:3d} loss {g['accuracy_loss']:+.4f} null mean "
                  f"{g['null']['mean']:.4f} p {g['p_value']:.3f} energy ratio {g['energy_ratio']:.2f} "
                  f"exploratory aligned-null p {g.get('exploratory_aligned_null', {}).get('p_value')} "
                  f"({time.time() - t2:.0f} s)", flush=True)
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, path)
        print(f"L{L} k{k} done in {time.time() - t1:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
