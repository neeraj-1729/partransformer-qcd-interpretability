#!/usr/bin/env python3
"""Stream ROOT files out of a JetClass tarball on Zenodo (record 6619768).

The tarballs are large (7.6 GB val, 30 GB test, 10 x 15 GB train) and each
member file holds 100k jets of a single class, in shuffled order. Streaming
lets you stop once you have what you need instead of downloading everything.

Examples:
    # one file of every class from the validation split (~1.5 GB)
    python3 scripts/get_jetclass.py val --per-class 1 -o data/jetclass
    # the full validation split
    python3 scripts/get_jetclass.py val -o data/jetclass
"""
import argparse
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

URL = "https://zenodo.org/api/records/6619768/files/{name}/content"
TARBALLS = {"val": "JetClass_Pythia_val_5M.tar", "test": "JetClass_Pythia_test_20M.tar"}
TARBALLS.update({f"train{i}": f"JetClass_Pythia_train_100M_part{i}.tar" for i in range(10)})
CLASSES = ["ZJetsToNuNu", "HToBB", "HToCC", "HToGG", "HToWW4Q", "HToWW2Q1L",
           "ZToQQ", "WToQQ", "TTBar", "TTBarLep"]


def jet_class(member_name):
    # e.g. val_5M/HToBB_120.root -> HToBB
    return Path(member_name).name.rsplit("_", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("split", choices=sorted(TARBALLS))
    ap.add_argument("-o", "--outdir", default="data/jetclass")
    ap.add_argument("--per-class", type=int, default=0,
                    help="stop once this many files of every class are on disk (0: all)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    have = Counter(jet_class(p.name) for p in out.rglob("*.root"))

    def done():
        return args.per_class and all(have[c] >= args.per_class for c in CLASSES)

    if done():
        print("already complete")
        return
    url = URL.format(name=TARBALLS[args.split])
    resume_at, failures = 0, 0  # byte offset of the next tar header to read
    while not done():
        curl = subprocess.Popen(["curl", "-sS", "-L", "--fail", "-r", f"{resume_at}-", url],
                                stdout=subprocess.PIPE)
        base = resume_at
        try:
            with tarfile.open(fileobj=curl.stdout, mode="r|") as tar:
                for m in tar:
                    # Resume point if the connection drops while this member streams.
                    resume_at = base + m.offset
                    if not (m.isfile() and m.name.endswith(".root")):
                        continue
                    cls = jet_class(m.name)
                    dest = out / Path(m.name).name
                    if dest.exists() or (args.per_class and have[cls] >= args.per_class):
                        continue  # tar streams cannot seek; just read past it
                    tmp = dest.with_suffix(".part")
                    with tar.extractfile(m) as src, open(tmp, "wb") as dst:
                        while chunk := src.read(1 << 20):
                            dst.write(chunk)
                    tmp.rename(dest)
                    have[cls] += 1
                    failures = 0
                    print(f"{dest.name} ({m.size / 1e6:.0f} MB)", flush=True)
                    if done():
                        break
                else:
                    break  # reached the end of the archive
        except (tarfile.ReadError, OSError) as e:
            failures += 1
            if failures > 10:
                raise
            print(f"stream interrupted ({e}); resuming at byte {resume_at}", flush=True)
            time.sleep(min(60, 2 ** failures))
        finally:
            curl.kill()
    missing = [c for c in CLASSES if args.per_class and have[c] < args.per_class]
    if missing:
        sys.exit(f"incomplete, missing: {' '.join(missing)}")


if __name__ == "__main__":
    main()
