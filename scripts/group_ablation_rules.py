#!/usr/bin/env python3
"""Apply the pre-registered WP3c decision rules (PLAN.md section 5) to group_ablation.py output.

With --sae-seed s (WP3e), only the results of SAE seed s are read (L{L}_k{k}_s{s}.json; seed 0 is
L{L}_k{k}.json) and the decisions go to decision_s{s}.json (seed 0: decision.json).

Example:
    python3 scripts/group_ablation_rules.py runs/group_ablation
    python3 scripts/group_ablation_rules.py runs/group_ablation_seeds --sae-seed 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rundir")
    ap.add_argument("--sae-seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.rundir)
    out = {}
    for f in sorted(run.glob("L*_k*.json")):
        parsed = groups.parse_result_name(f.stem)
        if parsed is None or parsed[2] != args.sae_seed:
            continue
        res = json.loads(f.read_text())
        if res.get("seed", 0) != args.sae_seed:
            raise SystemExit(f"{f}: seed {res.get('seed')} in the file, expected {args.sae_seed}")
        d = groups.decide(res)
        out[f.stem] = d
        pc = res["positive_control"]
        print(f"\n== {f.stem}: base accuracy {res['base_accuracy']:.4f}, {res['n_eval_jets']} held-out jets, "
              f"{res['n_null']} nulls")
        print(f"rule 1 positive control: accuracy {pc['accuracy_after']:.4f} after ablating every latent "
              f"(loss {pc['accuracy_loss']:.4f}) -> {'OK' if d['pipeline_ok'] else 'FAILED'}")
        print(f"rule 2 calibration: {'OK' if d['calibrated'] else 'FAILED (report, do not claim)'}")
        print(f"{'group':18s} {'kind':8s} {'size':>4s} {'loss':>8s} {'null':>7s} {'q95':>7s} {'p':>6s} {'energy':>6s} BH claim"
              f" | exploratory aligned-only null: p, energy ratio")
        for name, g in sorted(res["groups"].items(), key=lambda kv: (kv[1]["kind"] != "physics", -kv[1]["accuracy_loss"])):
            ex = g.get("exploratory_aligned_null", {})
            note = f"{ex['p_value']:.3f}, {ex['energy_ratio']:.2f}" if "p_value" in ex else "-"
            print(f"{name:18s} {g['kind']:8s} {g['size']:4d} {g['accuracy_loss']:+8.4f} {g['null']['mean']:7.4f} "
                  f"{g['null']['q95']:7.4f} {g['p_value']:6.3f} {g['energy_ratio']:6.2f} "
                  f"{'rej' if name in d['rejected'] else ' - '} {'YES' if name in d['claimed'] else ' - '} | {note}")
        print(f"poorly matched: {d['poorly_matched'] or 'none'}; claimed: {d['claimed'] or 'none'}")
    name = "decision.json" if args.sae_seed == 0 else f"decision_s{args.sae_seed}.json"
    (run / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
