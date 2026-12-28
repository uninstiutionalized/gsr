"""Build and resolve the portable GSR acoustic training split by filename."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import random

LIST = Path(__file__).with_name("clean500.txt")
TRAIN = Path("../data/train.tsv")


def key(path):
    return str(path).replace(chr(92), "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].casefold()


def catalog(path):
    with path.open() as f:
        for line in f:
            yield line.rstrip("\n").split("\t", 2)[2]


def select(raw, train=TRAIN):
    counts = Counter(key(p) for p in catalog(train))
    speech = {Path(p).name for p in catalog(train) if counts[key(p)] == 1 and "::" not in p}
    files = [raw / "gap_dnsmos" / f"{folder}/{name}.kept.csv"
             for folder, name in [("existing", "dns_read_speech"), ("existing", "vctk"),
                                  ("libritts/track1", "libritts")]]
    files += [raw / "local_prepared/dpcrn_dns3/audio" / source / "manifest.csv"
              for source in ("nnces", "seniortalk")]
    candidates = []
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                name = Path(row.get("filename") or row["file"]).name
                seconds = float(row.get("len_in_sec") or row["seconds"])
                if name in speech and seconds >= 0.5:
                    candidates.append((name, seconds))
    candidates.sort()
    random.Random(34).shuffle(candidates)
    selected = []
    total = 0
    for name, seconds in candidates:
        selected.append(name)
        total += seconds
        if total >= 500 * 3600:
            break
    if total < 500 * 3600 or len(set(map(key, selected))) != len(selected):
        raise ValueError("Insufficient unique clean audio")
    print(len(candidates), len(selected), total / 3600)
    return selected


def resolve(paths, names):
    wanted = {key(n): n for n in names}
    if len(wanted) != len(names):
        raise ValueError("Duplicate filename in selection")
    found = {}
    for path in paths:
        name = wanted.get(key(path))
        if name is None:
            continue
        if name in found:
            raise ValueError(f"Ambiguous {name}: {found[name]}, {path}")
        if Path(path).name != name:
            raise ValueError(f"Filename mismatch: {name}, {path}")
        found[name] = Path(path).absolute()
    missing = [n for n in names if n not in found]
    if missing:
        raise ValueError(f"Missing {len(missing)} recordings: {missing[:5]}")
    return [found[n] for n in names]


def match(root=None):
    paths = catalog(TRAIN) if root is None else (
        p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"} and p.is_file())
    return resolve(paths, LIST.read_text().splitlines())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", type=Path, help="D14 raw dataset root")
    group.add_argument("--root", type=Path, help="Extracted speech directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = select(args.build) if args.build else match(args.root)
    with args.output.open("x") as f:
        for row in rows:
            print(row, file=f)
    print(len(rows), args.output)
