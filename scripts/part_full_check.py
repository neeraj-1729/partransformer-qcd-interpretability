#!/usr/bin/env python3
"""ParT_full accuracy through jetsae.inputs on the 30k validation jets of the 2026-10 check (WP3h, PLAN.md section 5).

The first 3,000 jets of the ten files used for the validated accuracy (0.8595, PLAN.md section 4),
with inputs built twice: with the file's jet variables (as validated) and with the constituent-sum
jet axis used by WP3d, WP3g and WP3h.

Example:
    python3 scripts/part_full_check.py --device cuda -o runs/part_full/check.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from jetsae import inputs  # noqa: E402
from jetsae.data import read_jetclass  # noqa: E402
from jetsae.model import load_part, run  # noqa: E402

FILES = ["HToBB_120", "HToCC_122", "HToGG_124", "HToWW2Q1L_121", "HToWW4Q_121", "TTBar_121", "TTBarLep_124",
         "WToQQ_124", "ZJetsToNuNu_120", "ZToQQ_124"]
VALIDATED = 0.8595


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jetclass", default="data/jetclass")
    ap.add_argument("--jets", type=int, default=3000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    model = load_part("full", Path(__file__).resolve().parent.parent / "models", args.device)
    hits = {"file_jet": [], "constituent_axis": []}
    per_file = {}
    for name in FILES:
        d = read_jetclass(Path(args.jetclass) / f"{name}.root", max_jets=args.jets, extra=True)
        per_file[name] = {}
        for key, jet in (("file_jet", d["jet"]), ("constituent_axis", None)):
            f, v, m = inputs.build_inputs(d["p4"], d["mask"], "full", jet=jet, extra=d["extra"])
            logits, _ = run(model, f, v, m, device=args.device)
            h = logits.argmax(1) == d["label"]
            hits[key].append(h)
            per_file[name][key] = float(h.mean())
        print(name, per_file[name], flush=True)
    res = dict(validated=VALIDATED, n_jets=int(sum(len(h) for h in hits["file_jet"])), per_file=per_file)
    for key, h in hits.items():
        h = np.concatenate(h)
        res[key] = dict(accuracy=float(h.mean()), stat_error=float(h.std() / np.sqrt(len(h))))
    res["prediction_agreement_note"] = "accuracies only; validated value from scripts/extract.py (file jet)"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ("file_jet", "constituent_axis")}, "validated", VALIDATED)


if __name__ == "__main__":
    main()
