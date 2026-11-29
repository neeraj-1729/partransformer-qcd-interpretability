#!/usr/bin/env python3
"""Are the muon-aligned per-particle latents muon features, lepton features or isolation / hardness features?

For every seed-0 kin latent whose best observable in criteria.py is is_muon,
on the held-out tokens: firing rate by particle type; AUC of the activation
for muons against electrons and against charged hadrons; and firing rates
with the kinematics matched to the muons' (reweighting every particle type to
the muons' distribution in pT rank x relative isolation bins). Also the
particle mass m^2 = E^2 - |p|^2 by type in the inputs, since ParT_kin sees
log E, log pT, the angles and pairwise masses but no PID flag.

Example:
    python3 scripts/lepton_check.py --hook blocks.7 --device cuda -o runs/lepton
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from criteria import PID, load_heldout, load_heldout_inputs, load_sae, sparse_codes  # noqa: E402

ISO_CONE = 0.4
RANK_BINS = [0, 1, 3, 10, 1000]          # pT rank 0, 1-2, 3-9, >= 10
ISO_BINS = [0, 0.1, 0.5, 2, np.inf]      # sum of other pT within dR < 0.4, over own pT
SPECIFIC = 3.0                           # "x-specific": matched firing rate >= 3x the comparison's


def isolation(H, device, chunk=4096):
    """Relative isolation of every held-out token: sum of other pT within ISO_CONE / own pT."""
    jet, slot = H["jet_h"], H["meta"]["tok_slot"].astype(np.int64)
    n_jets, P = H["n_jets"], int(slot.max()) + 1
    grid = {}
    for name in ("tok_ptfrac", "tok_deta", "tok_dphi"):
        g = np.zeros((n_jets, P), dtype=np.float32)
        g[jet, slot] = H["meta"][name].astype(np.float32)
        grid[name] = g
    real = np.zeros((n_jets, P), dtype=bool)
    real[jet, slot] = True
    iso = np.zeros((n_jets, P), dtype=np.float32)
    for a in range(0, n_jets, chunk):
        pt, eta, phi, m = (torch.from_numpy(x[a:a + chunk]).to(device) for x in
                           (grid["tok_ptfrac"], grid["tok_deta"], grid["tok_dphi"], real))
        dr = torch.hypot(eta[:, :, None] - eta[:, None, :], phi[:, :, None] - phi[:, None, :])
        near = (dr < ISO_CONE) & m[:, None, :] & m[:, :, None]
        near &= ~torch.eye(P, dtype=torch.bool, device=device)[None]
        iso[a:a + chunk] = ((near * pt[:, None, :]).sum(2) / pt.clamp(min=1e-12)).cpu().numpy()
    return iso[jet, slot]


def auc(pos, neg):
    """P(score of a positive > a negative) + 0.5 P(tie)."""
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    ranks = np.empty(len(allv))
    sv = allv[order]
    _, first, counts = np.unique(sv, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hook", required=True)
    ap.add_argument("--tokens", default="runs/tokens")
    ap.add_argument("--saes", default="runs/sae_tokens")
    ap.add_argument("--jetclass", default="data/jetclass")
    ap.add_argument("--wp1", default="runs/kin")
    ap.add_argument("--prereg", default="runs/criteria")
    ap.add_argument("--amended", default="runs/criteria_fdr")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output-dir", required=True)
    args = ap.parse_args()
    dev, hook, t0 = args.device, args.hook, time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    H = load_heldout(Path(args.tokens), Path(args.saes), Path(args.wp1), hook)
    pid, rank = H["meta"]["tok_pid"], H["meta"]["tok_rank"].astype(np.int64)
    iso = isolation(H, dev)
    feats, vecs, mask, _ = load_heldout_inputs(Path(args.jetclass), H["files"], H["n_per"], H["held_jets"])
    p4 = vecs[H["jet_h"], :, H["meta"]["tok_slot"].astype(np.int64)].astype(np.float64)  # (T, 4)
    m2 = p4[:, 3] ** 2 - (p4[:, :3] ** 2).sum(1)
    del feats, vecs, mask
    print(f"hook {hook}: {H['n_tok']} held-out tokens ({time.time() - t0:.0f} s)")
    print("\nParticle mass in the inputs, tokens with E < 50 GeV (m = sign(m^2) sqrt|m^2|, GeV):")
    print("| type | tokens | median m | 5% | 95% | median relative isolation | median pT rank |\n|---|---|---|---|---|---|---|")
    for i, name in enumerate(PID):
        s = (pid == i) & (p4[:, 3] < 50)
        mm = np.sign(m2[s]) * np.sqrt(np.abs(m2[s]))
        print(f"| {name} | {(pid == i).sum()} | {np.median(mm):.4f} | {np.percentile(mm, 5):.4f} | "
              f"{np.percentile(mm, 95):.4f} | {np.median(iso[pid == i]):.3f} | {np.median(rank[pid == i]):.0f} |")

    ch = (pid == PID.index("charged_hadron")) & (p4[:, 3] < 50)
    mm = np.sqrt(np.clip(m2[ch], 0, None))
    print("\nCharged-hadron mass hypotheses (E < 50 GeV): " + ", ".join(
        f"{name} {np.mean(np.abs(mm - m0) < tol):.1%}" for name, m0, tol in
        (("pion 0.1396", 0.1396, 0.005), ("kaon 0.4937", 0.4937, 0.01), ("proton 0.9383", 0.9383, 0.01))))

    # kinematic bins and the reweighting of each type to the muons' distribution
    kbin = (np.digitize(rank, RANK_BINS) - 1) * (len(ISO_BINS) - 1) + (np.digitize(iso, ISO_BINS) - 1)
    n_bins = (len(RANK_BINS) - 1) * (len(ISO_BINS) - 1)
    mu = pid == PID.index("muon")
    w_mu = np.bincount(kbin[mu], minlength=n_bins) / mu.sum()

    def matched_rate(fire, sel):
        """Firing rate of tokens `sel`, reweighted to the muons' kinematic-bin distribution."""
        n = np.bincount(kbin[sel], minlength=n_bins)
        f = np.bincount(kbin[sel], weights=fire[sel], minlength=n_bins)
        ok = n > 0
        return float((w_mu[ok] * f[ok] / n[ok]).sum() / w_mu[ok].sum()), float(w_mu[ok].sum())

    amended = {}
    for f in Path(args.amended).glob(f"kin_{hook}.csv"):
        amended = {(int(r["latents"]), int(r["k"]), int(r["latent"])): r["learned"] == "True" for r in csv.DictReader(open(f))}
    rows = []
    for f in sorted(Path(args.prereg).glob(f"{hook}_L*_k*.csv")):
        sel = [r for r in csv.DictReader(open(f)) if r["best_observable"] == "is_muon"]
        if not sel:
            continue
        L, k = int(sel[0]["latents"]), int(sel[0]["k"])
        sae, _ = load_sae(Path(args.saes, f"kin_{hook}_L{L}_k{k}_s0.pt"), dev)
        idx, val = sparse_codes(sae, H["acts"]["kin"], dev)
        idx, val = idx.numpy(), val.numpy()
        for r in sel:
            lat = int(r["latent"])
            a = np.where(idx == lat, val, 0).sum(1)
            fire = (a > 0).astype(np.float64)
            row = dict(hook=hook, latents=L, k=k, latent=lat, freq=float(r["freq"]),
                       best_spearman=float(r["best_spearman"]), learned_prereg=r["learned"] == "True",
                       learned_amended=amended.get((L, k, lat), ""))
            for i, name in enumerate(PID):
                s = pid == i
                row[f"rate_{name}"] = float(fire[s].mean())
                row[f"matched_rate_{name}"], cover = matched_rate(fire, s)
                row[f"share_of_firing_{name}"] = float(fire[s].sum() / max(fire.sum(), 1))
            row["auc_mu_vs_e"] = auc(a[mu], a[pid == PID.index("electron")])
            row["auc_mu_vs_ch"] = auc(a[mu], a[pid == PID.index("charged_hadron")])
            hard_iso = (rank < 3) & (iso < 0.1)
            row["rate_hard_isolated_non_lepton"] = float(fire[hard_iso & (pid >= 0) & (pid <= 2)].mean())
            row["rate_hard_isolated_muon"] = float(fire[hard_iso & mu].mean())
            row["rate_hard_isolated_electron"] = float(fire[hard_iso & (pid == PID.index("electron"))].mean())
            m_mu, m_e = row["matched_rate_muon"], row["matched_rate_electron"]
            m_h = max(row["matched_rate_charged_hadron"], row["matched_rate_neutral_hadron"], row["matched_rate_photon"])
            row["verdict"] = ("muon-specific" if m_mu >= SPECIFIC * m_e and m_mu >= SPECIFIC * m_h else
                              "lepton" if min(m_mu, m_e) >= SPECIFIC * m_h else "isolation/hardness or other")
            rows.append(row)
        del sae, idx, val
    with open(out_dir / f"lepton_{hook}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} latents with best observable is_muon; muon kinematic bins covered by every type: "
          f"see matched rates. Learned latents (pre-registered or amended):")
    keys = ["latents", "k", "latent", "freq", "learned_prereg", "learned_amended", "rate_muon", "rate_electron",
            "rate_charged_hadron", "matched_rate_muon", "matched_rate_electron", "matched_rate_charged_hadron",
            "matched_rate_photon", "auc_mu_vs_e", "auc_mu_vs_ch", "rate_hard_isolated_non_lepton", "verdict"]
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        if r["learned_prereg"] or r["learned_amended"] is True:
            print("| " + " | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in keys) + " |")
    verdicts = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    print(f"\nall {len(rows)} is_muon latents: {verdicts}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
