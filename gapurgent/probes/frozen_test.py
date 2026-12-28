"""Generate held-out full test waveforms once. Pack as float32 plus a JSONL index."""
import argparse
from functools import lru_cache
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import tempfile

import numpy as np
import torch

from .gap import GapView


@lru_cache(maxsize=1)
def directory(root, lo, hi, seed):
    digest = hashlib.sha256()
    for f in ("../data/test_assets.tsv", "configs/d14_sim_validation.yaml"):
        digest.update(Path(f).read_bytes())
    return Path(root) / f"full-v2-{lo}-{hi}-{seed}-{digest.hexdigest()[:12]}"


@lru_cache(maxsize=1)
def simulator(lo, hi, seed):
    return GapView("test_assets", (lo, hi), seed)


def render(row):
    lo, hi, seed, path, uid = row
    x, _, meta = simulator(lo, hi, seed).render(path, uid, 0)
    if meta["length"] != len(x):
        raise ValueError(f"Truncated test audio: {uid}")
    return x.numpy(), meta


@lru_cache(maxsize=3)
def index(folder):
    rows = {}
    end = 0
    with (folder / "manifest.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["offset"] != end or row["uid"] in rows:
                raise ValueError(f"Invalid test index in {folder}")
            rows[row["uid"]] = row
            end += row["length"]
    if (folder / "audio.f32").stat().st_size != 4 * end:
        raise ValueError(f"Test cache incomplete in {folder}")
    return rows


def load_test(args, task, p, uid, target):
    folder = directory(args.test_root, *args.snr, args.seed) / task
    if not (folder / "manifest.jsonl").is_file():
        raise FileNotFoundError(f"Missing fixed test cache: {folder}. Run python -m probes.frozen_test")
    row = index(folder)[uid]
    if target != row["target"]:
        raise ValueError(f"Label mismatch for {uid}")
    x = np.fromfile(folder / "audio.f32", dtype="<f4", count=row["length"], offset=4 * row["offset"])
    return x, row


def build(args):
    from .understanding import records, ROOT
    torch.set_num_threads(1)
    root = directory(args.root, *args.snr, args.seed)
    root.mkdir(parents=True, exist_ok=True)
    for task in ("pr", "sid", "er"):
        labels, splits = records(task, False)
        rows = splits[-1]
        jobs = [(*args.snr, args.seed, p, str(p.relative_to(ROOT))) for p, _ in rows]
        target = root / task
        if target.exists():
            cached = index(target)
            if len(cached) != len(rows) or any(cached[j[-1]]["target"] != y for j, (_, y) in zip(jobs, rows)):
                raise ValueError(f"Stale labels in {target}")
            continue
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / task
            stage.mkdir()
            (stage / "labels.json").write_text(json.dumps(labels))
            with Pool(args.workers) as pool, (stage / "manifest.jsonl").open("w") as f, (stage / "audio.f32").open("wb") as audio:
                for i, ((x, meta), (_, y)) in enumerate(zip(pool.imap(render, jobs, chunksize=2), rows), 1):
                    print(json.dumps(dict(meta, target=y, offset=audio.tell() // 4)), file=f)
                    audio.write(x.astype("<f4", copy=False).tobytes())
                    if i % 250 == 0:
                        print(task, i, "/", len(rows), flush=True)
            if len(index(stage)) != len(rows):
                raise ValueError("Missing test examples")
            stage.rename(target)
        print("complete", task, len(rows), target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snr", nargs=2, type=int, default=(-5, 15))
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", default="../data/probe_test")
    build(parser.parse_args())
