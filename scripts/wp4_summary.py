#!/usr/bin/env python3
"""Numbers-only summaries of the WP4 outputs (runs/wp4), one paragraph per study, printed as Markdown.

Example:
    python3 scripts/wp4_summary.py runs/wp4 p1 p2 p3
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

FAMS = ["collinear_keep", "collinear_scale", "soft_massless"]
READ = ["mass", "sdmass", "width", "tau21", "tau32", "n_constituents", "ptd", "efp_mean"]


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def f(x, n=3):
    return "n/a" if x is None else f"{float(x):.{n}g}"


def classes(run):
    d = json.loads((run / "rules.json").read_text())
    q = d["quantities"]
    out = {}
    for name in ["logits"] + [f"probe_{r}" for r in READ]:
        out[name] = {fam: (q[fam][name]["cls"], q[fam][name]["R"], q[fam][name]["ci_lo"], q[fam][name]["ci_hi"],
                           q[fam][name].get("slope")) for fam in FAMS}
    return d, out


def p1(o):
    t = json.loads((o / "efn_pfn" / "training.json").read_text())
    acc = json.loads((o / "readout_erasure" / "accuracy.json").read_text())["part_kin_eval_accuracy"] if (o / "readout_erasure" / "accuracy.json").exists() else None
    s = [f"**P1a.** ParT_kin eval accuracy {f(acc, 4)} (constituent-sum axis)."]
    for k in ("efn", "pfn"):
        tk = t[k]
        d, c = classes(o / "efn_pfn" / k)
        s.append(f"{k.upper()}: eval accuracy {tk['eval_accuracy']:.4f}, best epoch {tk['best_epoch']} of {tk['epochs_run']}; "
                 f"readout eval R^2 " + ", ".join(f"{n} {v:.3f}" for n, v in tk["readout_eval_r2"].items())
                 + f", EFP median {tk['readout_eval_r2_efp_median']:.3f}. Rule 1 (primary) "
                 + ("passed" if d["rule1"]["passed"] else "FAILED") + ". Classes (collinear keep / collinear scale / soft massless; R): "
                 + "; ".join(f"{n.replace('probe_', '')} " + " / ".join(f"{v[0]} {f(v[1])}" for v in c[n].values()) for n in c)
                 + ". Per-EFP readouts safe-like/unsafe-like/undetermined: "
                 + "; ".join(f"{fam} {e['safe-like']}/{e['unsafe-like']}/{e['undetermined']}"
                             for fam, e in d["exploratory"]["per_efp_probe"].items() if fam in FAMS) + ".")
    d, c = classes(o / "efn_pfn" / "efn")
    ok = all(c[n][fam][0] == "safe-like" for n in ("probe_mass", "probe_efp_mean") for fam in FAMS)
    s.append(f"Pre-set reading, EFN mass and EFP-mean readouts safe-like in all three families: {'YES' if ok else 'NO'}.")
    d, c = classes(o / "efn_pfn" / "pfn")
    n_un = sum(c[f"probe_{r}"][fam][0] == "unsafe-like" for r in READ for fam in ("collinear_keep", "soft_massless"))
    s.append(f"PFN readouts unsafe-like in the primary modes: {n_un} of {2 * len(READ)} (readout, family) pairs.")
    s.append("\n**P1b.** Erased ranks " + json.dumps(json.loads((o / "readout_erasure" / "ranks.json").read_text())) + ". Held-out R^2 original / after n_const / after n_const+ptd: "
             + "; ".join(f"{r['readout']} {float(r['eval_r2_original']):.3f} / {float(r['eval_r2_erase_nconst']):.3f} / {float(r['eval_r2_erase_nconst_ptd']):.3f}"
                         for r in rows(o / "readout_erasure" / "r2.csv")) + ".")
    for k in ("erase_nconst", "erase_nconst_ptd"):
        d, c = classes(o / "readout_erasure" / k)
        s.append(f"{k}: " + "; ".join(f"{n.replace('probe_', '')} " + " / ".join(f"{v[0]} {f(v[1])}" for v in c[n].values())
                                     for n in c if n != "logits") + ".")
    rd = rows(o / "random_directions.csv")
    s.append("\n**P1c.** Null medians (covariance / isotropic) and 95th percentiles: " + "; ".join(
        f"{r['set']} {f(r['cov_median'])} [{f(r['cov_q95'])}] / {f(r['iso_median'])} [{f(r['iso_q95'])}]"
        for r in rd if r["readouts"] == "probe" and r["readout"] == "mass") + ".")
    for k in ("probe", "erase_nconst", "erase_nconst_ptd"):
        s.append(f"Percentile in the covariance null ({'original' if k == 'probe' else k} readouts): " + "; ".join(
            f"{st}: " + ", ".join(f"{r['readout']} {float(r['pct_cov']):.0f}" for r in rd if r["readouts"] == k and r["set"] == st)
            for st in dict.fromkeys(r["set"] for r in rd)) + ".")
    s.append("At or below the covariance-null median (original readouts): " + ", ".join(
        f"{r['readout']}@{r['set']}" for r in rd if r["readouts"] == "probe" and r["at_or_below_cov_median"] == "True") + " (none if empty).")
    re = rows(o / "readout_error.csv")
    s.append("\n**P1d.** Residual sd / R / signed shift [CI] / R over residual sd: " + "; ".join(
        f"{r['set']} {r['readout']} {float(r['residual_sd']):.3f} / {float(r['R']):.3f} / {float(r['signed_shift']):+.3f} "
        f"[{float(r['signed_shift_ci_lo']):+.3f}, {float(r['signed_shift_ci_hi']):+.3f}] / {float(r['R_over_residual_sd']):.3f}"
        for r in re) + ".")
    sh = json.loads((o / "split_handling.json").read_text())
    s.append(f"\n**P1e.** weaver-core {sh['weaver_version']}: lnDelta = log(delta.clamp(min=eps)), lnkT = log((ptmin*delta).clamp(min=eps)), "
             f"lnz = log((ptmin/(pti+ptj).clamp(min=eps)).clamp(min=eps)), lnm2 = log(to_m2(xi+xj, eps=eps)) with m2.clamp(min=eps); eps = {sh['eps']:g}. "
             "Exact keep-split daughters (median): " + ", ".join(f"{k} {v:.4f}" for k, v in sh["exact_split_daughters_median"].items())
             + "; fraction at the clamp: " + ", ".join(f"{k} {v:.3f}" for k, v in sh["exact_split_daughters_fraction_at_clamp"].items())
             + f". Unperturbed eval jets ({sh['n_jets']}): smallest pairwise Delta R quantiles "
             + ", ".join(f"{k}: {v:.3g}" for k, v in sh["min_delta_quantiles"].items())
             + "; fraction of jets with a pair below " + ", ".join(f"{k}: {v:.4f}" for k, v in sh["fraction_jets_min_delta_below"].items())
             + f"; fraction of {sh['n_pairs']} pairs at the lnDelta clamp {sh['fraction_pairs_ln_delta_at_clamp']:.3g}.")
    h = np.load(o / "irc_hist.npz")
    s.append("\n**P1f.** irc_hist.npz: 60 log bins 1e-8 to 10; exact-zero counts: " + ", ".join(
        f"{k[:-6]} {int(h[k])}" for k in h.files if k.endswith("__zero") and int(h[k]) > 0) + " (others 0).")
    return "\n".join(s)


def p2(o):
    r = rows(o / "additivity_controls.csv")
    return "**P2.** " + "; ".join(
        f"{x['network'].upper()}: {x['n_classified']} of {x['n_components']} components classified ({x['n_jets']} jets): additive {x['additive']}, "
        f"copying {x['copying']}, neither {x['neither']}; A median {f(x['A_median_classified'])}, max {f(x['A_max_classified'])}; "
        f"C median {f(x['C_median_classified'])}; S max {f(x['S_max_classified'])}" for x in r) + "."


def p3(o):
    s = []
    e = o / "erasure"
    cc = rows(e / "concept_corr.csv")
    s.append("**P3a.** Spearman (fit jets): " + "; ".join(
        f"{a['concept']}–{b}: {float(a[b]):+.2f}" for i, a in enumerate(cc) for b in list(a)[2 + i:]) + ".")
    s.append("EFP span (5-fold ridge R^2 / one-hot argmax accuracy, chance): " + "; ".join(
        f"{r['scalar']} {float(r['ridge_r2']):.3f} / {float(r['onehot_accuracy']):.3f} ({float(r['chance']):.3f})" for r in rows(e / "efp_span.csv")) + ".")
    s.append("\n**P3b.** T | C: ranks C -> C+T, loss(C), loss(C+T), increment, null mean [q95], p, BH, probe of T before / after C / after C+T (limit), complete, claimed: " + "; ".join(
        f"{r['target']} | {r['conditioning']}: {r['rank_C']} -> {r['rank_CT']}, {float(r['loss_C']):.4f}, {float(r['loss_CT']):.4f}, "
        f"{float(r['increment']):+.4f}, {f(r['null_mean'])} [{f(r['null_q95'])}], p {f(r['p'])}, BH {r['bh_rejected']}, probe {f(r['probe_T_before'])} / "
        f"{f(r['probe_T_after_C']) if r['probe_T_after_C'] else '-'} / {f(r['probe_T_after_CT'])} ({f(r['probe_limit'])}), {r['complete']}, {r['claimed']}"
        for r in rows(e / "conditional.csv")) + ".")
    k = json.loads((e / "known_all_binned.json").read_text())
    s.append(f"\n**P3c.** Base accuracy {k['base']['accuracy']:.4f}, whitened rank {k['whitened_rank']}. " + "; ".join(
        f"{n}: rank {c['rank']} ({c['z_columns']} concept columns){' NEAR-TOTAL ERASURE' if c['near_total_erasure'] else ''}, accuracy after "
        f"{c['erased']['accuracy']:.4f}, loss {c['accuracy_loss']:.4f}, null mean {c['null']['mean']:.4f} [q95 {c['null']['q95']:.4f}, max {c['null']['max']:.4f}], "
        f"p {f(c['p_value'])}; probes before -> after: " + ", ".join(
            f"{pn} {p['before']['score']:.3f}->{p['after']['score']:.3f}{'' if p['after']['complete'] else ' (incomplete)'}" for pn, p in c["probes"].items())
        + "; per-class recall loss: " + ", ".join(f"{v:+.3f}" if v is not None else "n/a" for v in c["class_loss"])
        for n, c in k["concepts"].items()) + ".")
    m = json.loads((o / "mass" / "results.json").read_text())
    s.append("\n**P3d.** ParT_kin accuracy unmodified " + f"{m['sets']['none']['accuracy']['value']:.4f}. " + "; ".join(
        f"{n}: d acc {r['d_accuracy']['value']:+.4f} [{r['d_accuracy']['ci'][0]:+.4f}, {r['d_accuracy']['ci'][1]:+.4f}], flips "
        f"{r['flip_rate']['value']:.4f}, BH-claimed classes {len(r['claimed_classes'])}" for n, r in m["sets"].items() if n != "none") + ".")
    if "matched_momentum_null" in m:
        s.append("matched_momentum_null: " + json.dumps(m["matched_momentum_null"]) + ".")
    sh = rows(o / "mass" / "input_shifts.csv")
    s.append("Mean |change| of the standardised inputs and pairwise features: " + "; ".join(
        f"{r['set']}: " + ", ".join(f"{c} {float(v):.3g}" for c, v in r.items() if c not in ("set", "n_particles", "n_pairs")) for r in sh) + ".")
    mp = m["muon_precision"]
    s.append(f"Muon precision ({mp['n_muons']} muons): |p| quantiles " + ", ".join(f"{q}: {v:.3g}" for q, v in mp["p_quantiles"].items())
             + " GeV; shift of ln E - ln pT (pion vs muon mass) " + ", ".join(f"{q}: {v:.3g}" for q, v in mp["shift_ln_e_minus_ln_pt_quantiles"].items())
             + f"; fraction above 1e-5 {mp['fraction_shift_above_1e-5']:.4f}; standardised shift above the float32 spacing "
             f"{mp['fraction_standardised_shift_above_float32_spacing']:.4f} (median spacing {mp['standardised_float32_spacing_median']:.3g}).")
    return "\n".join(s)


if __name__ == "__main__":
    o = Path(sys.argv[1])
    for part in sys.argv[2:]:
        print({"p1": p1, "p2": p2, "p3": p3}[part](o))
        print()
