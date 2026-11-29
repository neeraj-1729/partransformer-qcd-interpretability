#!/usr/bin/env python3
"""Apply the pre-registered WP3b decision rules (PLAN.md section 5) to concept_erasure.py output.

Rules, as registered on 2026-11-07:
1. Calibration: at a hook, if jet_eta or jet_phi has p <= 0.05, the null is
   treated as miscalibrated there; results are reported, not claimed.
2. Erasure check: complete only if the held-out linear probe after erasure is
   <= chance + 0.02 (categorical: 2-fold logistic accuracy vs majority rate)
   or R^2 <= 0.02 (continuous).
3. Claims: per hook, BH at q = 0.05 over the nine physics concepts, only for
   concepts passing rule 2, only at hooks passing rule 1. Family: all nine
   concepts (m = 9); a concept is claimed if BH rejects it and it passes rule 2.
   BH over only the rule-2-passing concepts is printed too, as a check that the
   reading of "only for concepts passing rule 2" does not change the outcome.
4. "Beyond known physics": accuracy after erasing known_all vs no erasure, the
   matched null and chance (0.1); an upper bound (linear erasure).

Example:
    python3 scripts/erasure_rules.py runs/erasure
"""
import argparse
import json
from pathlib import Path

PHYSICS = ["mass", "sdmass", "tau21", "tau32", "n_constituents", "ptd", "width", "efp", "known_all"]
NEG_CONTROLS = ["jet_eta", "jet_phi"]
ALPHA, Q, PROBE_TOL = 0.05, 0.05, 0.02


def bh(pvals, q):
    """Benjamini-Hochberg rejection set over a dict name -> p."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m, k_max = len(names), 0
    for i, n in enumerate(names, 1):
        if pvals[n] <= q * i / m:
            k_max = i
    return set(names[:k_max])


def probe_complete(c):
    pr = c["probe"]
    limit = pr["chance"] + PROBE_TOL if pr["categorical"] else PROBE_TOL
    return pr["after"] <= limit, limit


def decide(res):
    con = res["concepts"]
    calib = {n: con[n]["p_value"] for n in NEG_CONTROLS if n in con}
    calibrated = all(p is None or p > ALPHA for p in calib.values())
    complete = {n: probe_complete(con[n]) for n in PHYSICS}
    pv = {n: (con[n]["p_value"] if con[n]["p_value"] is not None else 1.0) for n in PHYSICS}
    rej9 = bh(pv, Q)
    rej_sub = bh({n: pv[n] for n in PHYSICS if complete[n][0]}, Q)
    claimed = sorted(n for n in rej9 if complete[n][0]) if calibrated else []
    ka = con["known_all"]
    beyond = dict(base_accuracy=res["base"]["accuracy"], after_known_all=ka["erased"]["accuracy"],
                  accuracy_loss=ka["accuracy_loss"], null_mean_loss=ka["null"]["mean"],
                  null_q95_loss=ka["null"]["q95"], p_value=ka["p_value"], chance=0.1,
                  above_chance=ka["erased"]["accuracy"] - 0.1, rank=ka["rank"],
                  probe_complete=complete["known_all"][0])
    rows = {n: dict(rank=con[n]["rank"], accuracy_loss=con[n]["accuracy_loss"], null_mean=con[n]["null"]["mean"],
                    null_q95=con[n]["null"]["q95"], p_value=con[n]["p_value"], probe_before=con[n]["probe"]["before"],
                    probe_after=con[n]["probe"]["after"], probe_limit=complete[n][1],
                    erasure_complete=complete[n][0], bh_reject_9=n in rej9, bh_reject_complete_only=n in rej_sub,
                    claimed=n in claimed)
            for n in PHYSICS}
    controls = {n: dict(rank=con[n]["rank"], accuracy_loss=con[n]["accuracy_loss"], null_mean=con[n]["null"]["mean"],
                        p_value=con[n]["p_value"], probe_before=con[n]["probe"]["before"],
                        probe_after=con[n]["probe"]["after"], chance=con[n]["probe"]["chance"])
                for n in NEG_CONTROLS + ["label"] if n in con}
    return dict(hook=res["hook"], n_fit_jets=res["n_fit_jets"], n_eval_jets=res["n_eval_jets"],
                n_null=res["args"]["n_null"], base=res["base"], calibration=calib, calibrated=calibrated,
                controls=controls, concepts=rows, claimed=claimed,
                bh_same_under_both_readings=(rej9 & {n for n in PHYSICS if complete[n][0]}) == rej_sub,
                beyond_known_physics=beyond)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rundir")
    args = ap.parse_args()
    run = Path(args.rundir)
    out = {}
    for f in sorted(run.glob("*.json")):
        if f.name == "decision.json" or f.name.endswith(".tmp.json"):
            continue
        d = decide(json.loads(f.read_text()))
        out[d["hook"]] = d
        print(f"\n== {d['hook']}: base accuracy {d['base']['accuracy']:.4f}, {d['n_fit_jets']} fit / "
              f"{d['n_eval_jets']} eval jets, {d['n_null']} nulls")
        print(f"rule 1 calibration: " + ", ".join(f"{k} p={v}" for k, v in d["calibration"].items())
              + f" -> {'OK' if d['calibrated'] else 'MISCALIBRATED (report, do not claim)'}")
        print(f"{'concept':15s} {'rank':>4s} {'loss':>7s} {'null':>7s} {'q95':>7s} {'p':>6s} "
              f"{'probe':>13s} {'limit':>6s} rule2 BH9 claim")
        for n, r in d["concepts"].items():
            print(f"{n:15s} {r['rank']:4d} {r['accuracy_loss']:+7.4f} {r['null_mean']:7.4f} {r['null_q95']:7.4f} "
                  f"{r['p_value']:6.3f} {r['probe_before']:6.3f}>{r['probe_after']:6.3f} {r['probe_limit']:6.3f} "
                  f"{'pass ' if r['erasure_complete'] else 'FAIL '} {'rej' if r['bh_reject_9'] else ' - '} "
                  f"{'YES' if r['claimed'] else ' - '}")
        for n, r in d["controls"].items():
            print(f"{n:15s} {r['rank']:4d} {r['accuracy_loss']:+7.4f} {r['null_mean']:7.4f} {'':7s} "
                  f"{r['p_value']:6.3f} {r['probe_before']:6.3f}>{r['probe_after']:6.3f} (chance {r['chance']:.3f})")
        b = d["beyond_known_physics"]
        print(f"rule 4: accuracy {b['base_accuracy']:.4f} -> {b['after_known_all']:.4f} after known_all "
              f"(loss {b['accuracy_loss']:.4f}, null mean {b['null_mean_loss']:.4f}, q95 {b['null_q95_loss']:.4f}, "
              f"p {b['p_value']}); {b['above_chance']:.4f} above chance 0.1 (upper bound)")
        print(f"claimed: {d['claimed'] or 'none'}; BH readings agree: {d['bh_same_under_both_readings']}")
    (run / "decision.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
