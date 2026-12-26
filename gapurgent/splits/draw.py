"""Reproduce test_assets_v1 from the original, pre-holdout D14 training TSV."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
import re

import numpy as np
import soundfile as sf


def isolated_wham(metadata):
    """Keep clips sharing no samples with any other tr clip, including dev."""
    tracks = defaultdict(list)
    with metadata.open() as f:
        for r in csv.DictReader(f):
            tracks[r["noise_file"]].append((int(r["start_sample_16k"]),
                                            int(r["end_sample_16k"]), r["utterance_id"]))
    for clips in tracks.values():
        clips.sort()
        previous_end = -1
        for i, (start, end, name) in enumerate(clips):
            if start >= previous_end and (i + 1 == len(clips) or end <= clips[i + 1][0]):
                yield name
            previous_end = max(previous_end, end)


def freesound_id(row):
    _, source, path = row
    if source == "fsd":
        return Path(path).stem
    if source == "dns":
        match = re.search(r"_Freesound_validated_([0-9]+)_[0-9]+[.]wav$", path)
        if match:
            return match[1]


def assets(manifest, root):
    with manifest.open() as f:
        for line in f:
            kind, source, path = line.rstrip("\n").split("\t", 2)
            if source in {"dns", "fsd", "wham", "rir"}:
                yield kind, source, Path(path).relative_to(root).as_posix()


def draw(train, validation, root):
    noise, rirs = [], []
    for row in assets(train, root):
        (rirs if row[0] == "rir" else noise).append(row)
    if len(set(noise)) != 116701 or len(set(rirs)) != 60168:
        raise ValueError("Expected the original pre-holdout training inventory")
    ids = Counter(freesound_id(r) for r in noise + list(assets(validation, root)))
    rng = random.Random(20261226)
    # Draw source proportions from the full noise pool, then restrict WHAM! to isolated clips.
    sampled = rng.sample(sorted(noise), 1000)
    reverbs = rng.sample(sorted(rirs), 100)
    isolated = set(isolated_wham(root / "wham_noise/metadata/noise_meta_tr.csv"))
    def eligible(row):
        uid = freesound_id(row)
        if uid and ids[uid] > 1:
            return False
        return row[1] != "wham" or Path(row[2]).name in isolated

    # Preserve the random source counts. Replace conflicting or silent files in-source.
    selected = sampled + reverbs
    used = set(selected)
    spare = defaultdict(list)
    for row in sorted(noise + rirs):
        if row not in used and eligible(row):
            spare[row[1]].append(row)
    for pool in spare.values():
        rng.shuffle(pool)
    result = []
    for row in selected:
        while True:
            if eligible(row):
                x, _ = sf.read(root / row[2], dtype="float32")
                if x.size and np.isfinite(x).all() and np.any(x):
                    result.append(row)
                    break
            row = spare[row[1]].pop()
    return sorted(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("datasets_root", type=Path)
    args = parser.parse_args()
    rows = draw(args.train, args.validation, args.datasets_root)
    print("kind\tsource\trelative_path")
    for row in rows:
        print(*row, sep="\t")
