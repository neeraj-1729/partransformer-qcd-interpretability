#!/usr/bin/env python3
"""Apply the pre-registered WP3d decision rules (PLAN.md section 5) to irc_response.py output.

Response R_y = mean over jets of |dy| / sd(y), sd over the unperturbed evaluation jets;
95% CIs are percentiles of 1,000 bootstrap resamples of jets (the same resamples for every
quantity, jetsae.irc.bootstrap_counts). Scale: R_ref = R of n_constituents at the test
point; floor = max(10 x R under the constituent permutation, 0.01 x R_ref).
  collinear (test point: exact split): unsafe-like if CI_lo > 0.1 R_ref; safe-like if
    CI_hi < floor; otherwise undetermined.
  soft (test point: f = 1e-5): unsafe-like if CI_lo > 0.1 R_ref and the slope of log R vs
    log f over f = 1e-5, 1e-4, 1e-3 is <= 0.2; safe-like if the slope's CI_lo >= 0.5 or
    CI_hi < floor; otherwise undetermined.
Primary modes: collinear "keep" (daughters keep the parent's mass), soft massless; the
secondary modes ("scale", charged-pion mass) flag mass-sensitive quantities. Rules 1-4 as
registered; writes rules.json and CSV tables to the run directory.

Example:
    python3 scripts/irc_rules.py runs/irc
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import groups, irc  # noqa: E402

HOOK = "blocks.7"
Q = 0.05
MIN_RHO = 0.3
SOFT_F = (1e-5, 1e-4, 1e-3)
# (family, kind, mode, test set, curve sets)
FAMILIES = [
    ("collinear_keep", "col", "keep", "col_keep_a0", ["col_keep_a0", "col_keep_a0.001", "col_keep_a0.01", "col_keep_a0.1"]),
    ("collinear_scale", "col", "scale", "col_scale_a0", ["col_scale_a0", "col_scale_a0.001", "col_scale_a0.01", "col_scale_a0.1"]),
    ("soft_massless", "soft", "m0", "soft_m0_f1e-05", [f"soft_m0_f{f:g}" for f in (1e-5, 1e-4, 1e-3, 1e-2)]),
    ("soft_pion", "soft", "mpi", "soft_mpi_f1e-05", [f"soft_mpi_f{f:g}" for f in (1e-5, 1e-4, 1e-3, 1e-2)]),
    # exploratory
    ("collinear_keep_random", "col", "keep", "col_keep_random_a0", ["col_keep_random_a0"]),
    ("collinear_scale_random", "col", "scale", "col_scale_random_a0", ["col_scale_random_a0"]),
    ("collinear_keep_z0.1", "col", "keep", "col_keep_z0.1_a0", ["col_keep_z0.1_a0"]),
    ("collinear_scale_z0.1", "col", "scale", "col_scale_z0.1_a0", ["col_scale_z0.1_a0"]),
]
PRIMARY = {"col": "collinear_keep", "soft": "soft_massless"}
SECONDARY = {"col": "collinear_scale", "soft": "soft_pion"}
UNSAFE_OBS = {"col": {"n_constituents", "ptd"}, "soft": {"n_constituents"}}
PROBE_OF = {"mass": "mass", "sdmass": "sdmass", "width": "width", "tau21": "tau21", "tau32": "tau32",
            "n_constituents": "n_constituents", "ptd": "ptd", "efp_mean": "efp_mean"}


def slope(R, axis=-1):
    """Least-squares slope of ln R vs ln f over SOFT_F, along `axis` (length 3)."""
    x = np.log(np.array(SOFT_F))
    x = x - x.mean()
    y = np.log(np.maximum(np.moveaxis(np.asarray(R, dtype=np.float64), axis, -1), 1e-300))  # float32 draws: 1e-300 would underflow
    return ((y - y.mean(-1, keepdims=True)) * x).sum(-1) / (x ** 2).sum()


def classify(fam_kind, R_test, lo, hi, R_ref, floor, slope_pt=None, slope_lo=None):
    unsafe = lo > 0.1 * R_ref
    if fam_kind == "soft":
        unsafe = unsafe & (slope_pt <= 0.2)
        safe = (slope_lo >= 0.5) | (hi < floor)
    else:
        safe = hi < floor
    out = np.where(unsafe & ~safe, "unsafe-like", np.where(safe & ~unsafe, "safe-like", "undetermined"))
    return out, unsafe & safe  # second: both conditions met (reported as a conflict, undetermined)


class Small:
    """Logits, probes and references: per-jet |dy| / sd, reduced to R and bootstrap draws."""

    def __init__(self, run, meta):
        base = np.load(run / "raw" / "unperturbed.npz")
        self.N = len(base["label"])
        self.counts = irc.bootstrap_counts(self.N, meta["args"]["n_boot"], meta["args"]["boot_seed"]).astype(np.float64)
        self.ref_names, self.probe_names = list(meta["ref_names"]), list(meta["probe_names"])
        self.sd = dict(ref=base["ref"].std(0), probe=base["probe"].std(0), logits=base["logits"].std(0))
        self.base_logits, self.label = base["logits"], base["label"]
        self.run = run
        self.cache = {}
        ref_efp = [i for i, n in enumerate(self.ref_names) if n.startswith("efp")]
        probe_efp = [i for i, n in enumerate(self.probe_names) if n.startswith("efp")]
        # quantity name -> (array key, columns, aggregation over columns)
        self.q = {"logits": ("logits", list(range(10)), "mean")}
        self.q.update({f"logit_{c}": ("logits", [c], "mean") for c in range(10)})
        for n in self.probe_names[:7]:
            self.q[f"probe_{n}"] = ("probe", [self.probe_names.index(n)], "mean")
        self.q["probe_efp_mean"] = ("probe", probe_efp, "mean")
        for n in [n for n in self.ref_names if not n.startswith("efp")]:
            self.q[f"ref_{n}"] = ("ref", [self.ref_names.index(n)], "mean")
        self.q["ref_efp_median"] = ("ref", ref_efp, "median")
        self.q["ref_efp_mean"] = ("ref", ref_efp, "mean")
        self.efp_cols = dict(ref=ref_efp, probe=probe_efp)

    def load(self, s):
        if s not in self.cache:
            d = np.load(self.run / "raw" / f"{s}.npz")
            self.cache[s] = {k: np.abs(d[f"d_{k}"].astype(np.float64)) / np.maximum(self.sd[k], 1e-300)
                             for k in ("ref", "probe", "logits")}
            self.cache[s]["pred"] = d["pred"]
        return self.cache[s]

    def R(self, s, draws=False, per_column=None):
        """{quantity: R} (draws: (B,) arrays); per_column: ("ref"|"probe") -> per-EFP R."""
        a = self.load(s)
        if per_column:
            x = a[per_column][:, self.efp_cols[per_column]]
            return (self.counts @ x / self.N) if draws else x.mean(0)
        if (s, draws) in self.cache:
            return self.cache[(s, draws)]
        out = {}
        col_R = {k: (self.counts @ a[k] / self.N) if draws else a[k].mean(0) for k in ("ref", "probe", "logits")}
        self.cache[(s, draws)] = out
        for name, (key, cols, agg) in self.q.items():
            v = col_R[key][..., cols]
            out[name] = v.mean(-1) if agg == "mean" else np.median(v, -1)
        return out


def ci(d):
    return np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


def family_tables(small, fams, meta):
    """Per family: point R, CI at the test point, slope, R_ref, floor and class for every small quantity."""
    perm = small.R("permutation")
    out = {}
    for fam, kind, mode, test, curve in fams:
        pt = small.R(test)
        lo, hi = ci_dict(small.R(test, draws=True))
        R_ref = pt["ref_n_constituents"]
        res = {}
        if kind == "soft":
            pts = [small.R(s) for s in curve[:3]]
            drs = [small.R(s, draws=True) for s in curve[:3]]
        for q in pt:
            floor = max(10 * perm[q], 0.01 * R_ref)
            sl = sl_lo = sl_hi = None
            if kind == "soft":
                sl = float(slope(np.array([p[q] for p in pts])))
                sd = slope(np.stack([d[q] for d in drs], -1))
                sl_lo, sl_hi = (float(v) for v in np.percentile(sd, [2.5, 97.5]))
            cls, conflict = classify(kind, pt[q], lo[q], hi[q], R_ref, floor, sl, sl_lo)
            res[q] = dict(R=float(pt[q]), ci_lo=float(lo[q]), ci_hi=float(hi[q]), noise_floor=float(perm[q]),
                          floor=float(floor), R_ref=float(R_ref), slope=sl, slope_ci_lo=sl_lo, slope_ci_hi=sl_hi,
                          cls=str(cls), conflict=bool(conflict),
                          curve={s: float(small.R(s)[q]) for s in curve})
        out[fam] = res
    return out


def ci_dict(draws):
    lo = {q: float(np.percentile(v, 2.5)) for q, v in draws.items()}
    hi = {q: float(np.percentile(v, 97.5)) for q, v in draws.items()}
    return lo, hi


def per_efp_classes(small, fams, key):
    """Exploratory: class of each EFP (reference or probe) per family, as counts."""
    perm = small.R("permutation", per_column=key)
    out = {}
    for fam, kind, mode, test, curve in fams:
        R_ref = small.R(test)["ref_n_constituents"]
        pt, d = small.R(test, per_column=key), small.R(test, draws=True, per_column=key)
        lo, hi = ci(d)
        floor = np.maximum(10 * perm, 0.01 * R_ref)
        sl = sl_lo = None
        if kind == "soft":
            sl = slope(np.stack([small.R(s, per_column=key) for s in curve[:3]], -1))
            sl_lo = np.percentile(slope(np.stack([small.R(s, draws=True, per_column=key) for s in curve[:3]], -1)),
                                  2.5, axis=0)
        cls, _ = classify(kind, pt, lo, hi, R_ref, floor, sl, sl_lo)
        out[fam] = {c: int((cls == c).sum()) for c in ("safe-like", "unsafe-like", "undetermined")}
    return out


def latent_classes(run, variant, config, fams, R_ref):
    """Class of every eligible latent of one SAE per family; returns (eligible, {fam: classes}, {fam: R})."""
    d = np.load(run / "raw" / f"latents_{variant}_{config}.npz")
    sets, draw_sets = list(d["sets"]), list(d["draw_sets"])
    R = {s: d["R"][i] for i, s in enumerate(sets)}
    draws = lambda s: d["draws"][draw_sets.index(s)]  # noqa: E731
    perm = R["permutation"]
    cls, resp = {}, {}
    for fam, kind, mode, test, curve in fams:
        lo, hi = ci(draws(test))
        floor = np.maximum(10 * perm, 0.01 * R_ref[fam])
        sl = sl_lo = None
        if kind == "soft":
            sl = slope(np.stack([R[s] for s in curve[:3]], -1))
            sl_lo = np.percentile(slope(np.stack([draws(s) for s in curve[:3]], -1)), 2.5, axis=0)
        cls[fam], _ = classify(kind, R[test], lo, hi, R_ref[fam], floor, sl, sl_lo)
        resp[fam] = R[test]
    return d["eligible"], cls, resp, R


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rundir")
    ap.add_argument("--criteria", default="runs/criteria")
    args = ap.parse_args()
    run = Path(args.rundir)
    meta = json.loads((run / "response_meta.json").read_text())
    small = Small(run, meta)
    tab = family_tables(small, FAMILIES, meta)
    C = lambda fam, q: tab[fam][q]["cls"]  # noqa: E731

    # --- rule 1: reference check (primary modes; secondary reported) ---
    def rule1(col, soft):
        want = [("ref_efp_median", "safe-like", "safe-like"), ("ref_mass", "safe-like", "safe-like"),
                ("ref_sdmass", "safe-like", "safe-like"), ("ref_n_constituents", "unsafe-like", "unsafe-like"),
                ("ref_ptd", "unsafe-like", "safe-like")]
        rows = [dict(quantity=q, collinear=C(col, q), collinear_expected=wc, soft=C(soft, q), soft_expected=ws,
                     ok=C(col, q) == wc and C(soft, q) == ws) for q, wc, ws in want]
        return dict(passed=all(r["ok"] for r in rows), checks=rows)

    r1 = rule1(PRIMARY["col"], PRIMARY["soft"])
    r1_secondary = rule1(SECONDARY["col"], SECONDARY["soft"])

    # --- rule 2: logits and probes, match with the observable's own class ---
    rule2 = []
    for q in ["logits"] + [f"probe_{p}" for p in PROBE_OF]:
        obs = None if q == "logits" else "ref_" + PROBE_OF[q[6:]]
        row = dict(quantity=q, observable=obs)
        for kind in ("col", "soft"):
            p, s = PRIMARY[kind], SECONDARY[kind]
            row[f"{kind}_class"] = C(p, q)
            row[f"{kind}_class_secondary"] = C(s, q)
            row[f"{kind}_mass_sensitive"] = C(p, q) != C(s, q)
            if obs:
                row[f"{kind}_observable_class"] = C(p, obs)
                row[f"{kind}_matches_observable"] = C(p, q) == C(p, obs)
                row[f"{kind}_observable_mass_sensitive"] = C(p, obs) != C(s, obs)
        rule2.append(row)

    # --- latents: rule 3 (population) and rule 4 (alignment) ---
    configs = sorted({k.split("_", 1)[1] for k in meta["eligible"] if k.startswith("kin_L")},
                     key=lambda c: (int(c.split("_")[0][1:]), int(c.split("_k")[1])))
    R_ref = {fam: tab[fam]["ref_n_constituents"]["R"] for fam, *_ in FAMILIES}
    pop, p_pop, p_pop_sec, align, p_align, latent_rows, groups_rows = [], {}, {}, [], {}, [], []
    for config in configs:
        L, k = config[1:].split("_k")
        cls = {}
        for v in ("kin", "kin_random", "kin_shuffled"):
            elig, c, resp, Rall = latent_classes(run, v, config, FAMILIES, R_ref)
            cls[v] = (elig, c)
            if v == "kin":
                kin_R, kin_resp = Rall, resp
        for fam, kind, *_ in FAMILIES:
            row = dict(config=config, family=fam, primary=fam == PRIMARY.get(kind),
                       exploratory=fam not in (PRIMARY[kind], SECONDARY[kind]))
            for v in ("kin", "kin_random", "kin_shuffled"):
                c = cls[v][1][fam]
                row[f"{v}_n"] = int(len(c))
                for name in ("unsafe-like", "safe-like", "undetermined"):
                    row[f"{v}_{name}"] = int((c == name).sum())
                row[f"{v}_frac_unsafe"] = float((c == "unsafe-like").mean()) if len(c) else float("nan")
            ps = {}
            for ctl in ("kin_random", "kin_shuffled"):
                x1, n1, x2, n2 = row["kin_unsafe-like"], row["kin_n"], row[f"{ctl}_unsafe-like"], row[f"{ctl}_n"]
                res = fisher_exact([[x1, n1 - x1], [x2, n2 - x2]])
                ps[ctl] = float(res.pvalue)
                row[f"p_vs_{ctl}"] = ps[ctl]
                row[f"odds_vs_{ctl}"] = float(res.statistic)
            row["p_max"] = max(ps.values())
            if fam == PRIMARY.get(kind):
                p_pop[(config, kind)] = row["p_max"]
            elif fam == SECONDARY.get(kind):
                p_pop_sec[(config, kind)] = row["p_max"]
            pop.append(row)

        # rule 4 on kin latents, with the alignment from runs/criteria
        with open(Path(args.criteria) / f"{HOOK}_L{L}_k{k}.csv", newline="") as fh:
            crit = {int(r["latent"]): r for r in csv.DictReader(fh)}
        elig, kc = cls["kin"]
        pos = {lat: i for i, lat in enumerate(elig)}
        aligned = [lat for lat in elig if float(crit[lat]["best_spearman"]) >= MIN_RHO]
        for kind in ("col", "soft"):
            for fam in (PRIMARY[kind], SECONDARY[kind]):
                unsafe_obs = np.array([crit[lat]["best_observable"] in UNSAFE_OBS[kind] for lat in aligned], bool)
                unsafe_lat = np.array([kc[fam][pos[lat]] == "unsafe-like" for lat in aligned], bool)
                t = [[int((unsafe_obs & unsafe_lat).sum()), int((unsafe_obs & ~unsafe_lat).sum())],
                     [int((~unsafe_obs & unsafe_lat).sum()), int((~unsafe_obs & ~unsafe_lat).sum())]]
                res = fisher_exact(t)
                row = dict(config=config, family=fam, primary=fam == PRIMARY[kind], n_aligned=len(aligned),
                           unsafe_obs_unsafe_latent=t[0][0], unsafe_obs_other_latent=t[0][1],
                           safe_obs_unsafe_latent=t[1][0], safe_obs_other_latent=t[1][1],
                           odds_ratio=float(res.statistic), p=float(res.pvalue))
                if fam == PRIMARY[kind]:
                    p_align[(config, kind)] = row["p"]
                align.append(row)
        # per-latent rows (kin) and exploratory per-group fractions
        for i, lat in enumerate(elig):
            r = crit[lat]
            latent_rows.append(dict(config=config, latent=int(lat), freq=float(r["freq"]),
                                    best_observable=r["best_observable"], best_spearman=float(r["best_spearman"]),
                                    learned=r.get("learned"), noise_floor=float(kin_R["permutation"][i]),
                                    **{f"R_{fam}": float(kin_resp[fam][i]) for fam, *_ in FAMILIES},
                                    **{f"class_{fam}": str(kc[fam][i]) for fam, *_ in FAMILIES}))
        for obs in sorted({crit[lat]["best_observable"] for lat in aligned}):
            members = [pos[lat] for lat in aligned if crit[lat]["best_observable"] == obs]
            groups_rows.append(dict(config=config, best_observable=obs, n=len(members),
                                    **{f"frac_unsafe_{fam}": float(np.mean(kc[fam][members] == "unsafe-like"))
                                       for fam, *_ in FAMILIES}))

    rej_pop = groups.bh({f"{c}|{k}": p for (c, k), p in p_pop.items()}, Q)
    rej_align = groups.bh({f"{c}|{k}": p for (c, k), p in p_align.items()}, Q)
    rej_pop_sec = groups.bh({f"{c}|{k}": p for (c, k), p in p_pop_sec.items()}, Q)
    for row in pop:
        kind = "col" if row["family"].startswith("collinear") else "soft"
        key = f"{row['config']}|{kind}"
        if row["family"] == PRIMARY[kind]:
            row["bh_rejected"] = key in rej_pop
            row["claimed"] = bool(r1["passed"] and key in rej_pop)
        elif row["family"] == SECONDARY[kind]:
            row["bh_rejected_secondary"] = key in rej_pop_sec
    for row in align:
        kind = "col" if row["family"].startswith("collinear") else "soft"
        if row["primary"]:
            row["bh_rejected"] = f"{row['config']}|{kind}" in rej_align
            row["claimed"] = bool(r1["passed"] and row["bh_rejected"])

    # --- exploratory: prediction flips and accuracy change per set ---
    acc0 = float((small.base_logits.argmax(1) == small.label).mean())
    flips = []
    for s in meta["sets"]:
        pred = small.load(s)["pred"]
        flips.append(dict(set=s, flip_rate=float((pred != small.base_logits.argmax(1)).mean()),
                          accuracy=float((pred == small.label).mean()),
                          accuracy_change=float((pred == small.label).mean() - acc0)))

    decision = dict(
        n_eval=meta["n_eval"], n_excluded_full=meta["n_excluded_full"], base_accuracy=acc0,
        rule1=r1, rule1_secondary_modes=r1_secondary, claims_allowed=r1["passed"], rule2=rule2,
        rule3=dict(rows=[r for r in pop if not r["exploratory"]], bh_rejected=sorted(rej_pop),
                   bh_rejected_secondary=sorted(rej_pop_sec)),
        rule4=dict(rows=align, bh_rejected=sorted(rej_align)),
        exploratory=dict(per_efp_reference=per_efp_classes(small, FAMILIES, "ref"),
                         per_efp_probe=per_efp_classes(small, FAMILIES, "probe"), flips=flips,
                         population_exploratory_families=[r for r in pop if r["exploratory"]]),
        quantities=tab, probe_cv_r2=dict(zip(meta["probe_names"], meta["probe_cv_r2"])),
        probe_eval_r2=dict(zip(meta["probe_names"], meta["probe_eval_r2"])))
    (run / "rules.json").write_text(json.dumps(decision, indent=1))

    def write(name, rows):
        if not rows:
            return
        with open(run / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)

    qrows = []
    for fam, res in tab.items():
        for q, r in res.items():
            qrows.append(dict(family=fam, quantity=q, **{k: v for k, v in r.items() if k != "curve"},
                              **{f"R_{s}": v for s, v in r["curve"].items()}))
    write("quantities.csv", qrows)
    write("rule1.csv", [dict(modes="primary", **r) for r in r1["checks"]] +
          [dict(modes="secondary", **r) for r in r1_secondary["checks"]])
    write("rule2.csv", rule2)
    write("population.csv", pop)
    write("alignment.csv", align)
    write("alignment_groups.csv", groups_rows)
    write("latents_kin.csv", latent_rows)
    write("flips.csv", flips)

    # --- summary ---
    print(f"{meta['n_eval']} evaluation jets, {meta['n_excluded_full']} excluded at 128 particles; "
          f"base accuracy {acc0:.4f}")
    for fam in ("collinear_keep", "collinear_scale", "soft_massless", "soft_pion"):
        print(f"\n== {fam}: R_ref (n_constituents) {tab[fam]['ref_n_constituents']['R']:.4g}")
        for q, r in tab[fam].items():
            if q.startswith("logit_"):
                continue
            s = f" slope {r['slope']:.2f} [{r['slope_ci_lo']:.2f}, {r['slope_ci_hi']:.2f}]" if r["slope"] is not None else ""
            print(f"  {q:24s} R {r['R']:.3e} [{r['ci_lo']:.3e}, {r['ci_hi']:.3e}] floor {r['floor']:.2e}{s} "
                  f"-> {r['cls']}{' (conflict)' if r['conflict'] else ''}")
    print(f"\nrule 1 (primary modes): {'PASSED' if r1['passed'] else 'FAILED'}; secondary modes: "
          f"{'passed' if r1_secondary['passed'] else 'failed'}")
    for r in r1["checks"]:
        print(f"  {r['quantity']:20s} collinear {r['collinear']} (want {r['collinear_expected']}), "
              f"soft {r['soft']} (want {r['soft_expected']})")
    print("\nrule 2:")
    for r in rule2:
        print(f"  {r['quantity']:22s} col {r['col_class']:12s} soft {r['soft_class']:12s}" +
              (f" | observable col {r['col_observable_class']:12s} soft {r['soft_observable_class']:12s} "
               f"match col {r['col_matches_observable']} soft {r['soft_matches_observable']}" if r["observable"] else "") +
              f" | mass-sensitive col {r['col_mass_sensitive']} soft {r['soft_mass_sensitive']}")
    print("\nrule 3 (primary):")
    for r in pop:
        if r["primary"]:
            print(f"  {r['config']} {r['family']:16s} unsafe kin {r['kin_unsafe-like']}/{r['kin_n']} "
                  f"random {r['kin_random_unsafe-like']}/{r['kin_random_n']} shuffled "
                  f"{r['kin_shuffled_unsafe-like']}/{r['kin_shuffled_n']} p {r['p_vs_kin_random']:.3g} / "
                  f"{r['p_vs_kin_shuffled']:.3g} BH {r['bh_rejected']} claimed {r['claimed']}")
    print("\nrule 4 (primary):")
    for r in align:
        if r["primary"]:
            print(f"  {r['config']} {r['family']:16s} aligned {r['n_aligned']} table "
                  f"[[{r['unsafe_obs_unsafe_latent']}, {r['unsafe_obs_other_latent']}], "
                  f"[{r['safe_obs_unsafe_latent']}, {r['safe_obs_other_latent']}]] OR {r['odds_ratio']:.3g} "
                  f"p {r['p']:.3g} BH {r['bh_rejected']} claimed {r['claimed']}")


if __name__ == "__main__":
    main()
