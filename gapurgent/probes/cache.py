"""Extract encodings once per split and checkpoint, in bounded CPU shards."""
import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .features import feature_spec, features, load_encoder
from .pairs import Pairs, HOP, WINDOW, read_pairs, read_scp


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@torch.no_grad()
def extract(args):
    if args.protocol_train:
        import os
        from splits.clean500 import LIST, match
        from .protocol import TASKS, SEED, SNR
        args.gap_split, args.seed, args.snr = "train", SEED, SNR
        root = os.environ.get("PROBE_CLEAN_ROOT")
        paths = match(Path(root) if root else None)
        if len(paths) != TASKS["acoustic"]["train"]:
            raise ValueError("Unexpected clean500 selection size")
        args.pairs = LIST
        pairs = [(p.name, p, p, "default") for p in paths[:args.limit]]
    else:
        pairs = read_pairs(args.pairs, args.root, args.limit)
    if args.hours and not args.protocol_train:
        lengths = read_scp(args.pairs / "speech_length.scp")
        rates = read_scp(args.pairs / "utt2fs")
        random.Random(34).shuffle(pairs)
        seconds = 0
        for count, (uid, *_) in enumerate(pairs, 1):
            seconds += int(lengths[uid]) / int(rates[uid])
            if seconds >= args.hours * 3600:
                break
        pairs = pairs[:count]
    gap = None
    if args.gap_split:
        from .gap import GapView
        gap = GapView(args.gap_split, args.snr, args.seed)
    loader = DataLoader(Pairs(pairs, args.task, args.skip_invalid, gap),
                        batch_size=None, num_workers=args.workers)
    model = load_encoder(args.encoder, args.layer, args.device)
    signature = dict(version=2, encoder_sha256=digest(args.encoder), plc=args.plc,
                     **feature_spec(model))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    files, segments, buffers, samples = [], [], {}, []
    frames = 0
    clean_paths = set()
    skipped = 0

    def flush():
        part = f"part-{len(files):06d}.pt"
        tensors = {k: torch.cat(v) for k, v in buffers.items()}
        torch.save(dict(segments=segments, samples=samples, **tensors), out / part)
        files.append(part)

    for i, (uid, group, noisy, targets) in enumerate(tqdm(loader, desc="Extract")):
        if noisy is None:
            with (out / "skipped.jsonl").open("a", encoding="utf-8") as fp:
                print(json.dumps(dict(id=uid, reason=group)), file=fp)
            skipped += 1
            continue
        if gap is not None:
            with (out / "degradations.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(group), file=log)
            group = "gap"
        clean_paths.add(str(pairs[i][2]))
        # Never feed the reference to the encoder. Process one complete utterance
        # at a time to avoid both attention and layer norm over batch padding.
        z = features(model, noisy.to(args.device), mask=args.plc).half().cpu()
        length = 1 + (len(noisy) - WINDOW) // HOP
        samples.append(len(noisy))
        for key, value in dict(z=z[:length], **targets).items():
            if len(value) != length or not torch.isfinite(value).all():
                raise ValueError(f"{uid}: unexpected length or non-finite {key}")
            buffers.setdefault(key, []).append(value)
        segments.append((uid, group, length))
        frames += length
        if frames >= 32000:
            flush()
            segments, buffers, frames, samples = [], {}, 0, []
    if frames:
        flush()
    if not files:
        raise ValueError("No valid pairs")
    print(f"Used {len(pairs)-skipped} pairs, skipped {skipped}")
    # Write the index last so an interrupted cache is never used as a full split.
    write_json(out / "index.json", dict(signature=signature, files=files, task=args.task,
               encoder=str(args.encoder.resolve()), source=str(args.pairs.resolve()),
               gap_split=args.gap_split,
               snr=args.snr if gap is not None else None,
               seed=args.seed if gap is not None else None,
               unique_paths=len(clean_paths), clean_paths=sorted(clean_paths), count=len(pairs)-skipped, skipped=skipped))


class FrameStore:
    """Packed FP16 frames for weighted PR. Only the current batch lives in RAM."""

    def __init__(self, directory):
        self.file = tempfile.TemporaryFile(dir=directory)
        self.index = []

    def append(self, row):
        z, target = row
        self.index.append((self.file.tell(), z.shape, target))
        z.numpy().tofile(self.file)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        offset, shape, target = self.index[i]
        self.file.seek(offset)
        x = np.fromfile(self.file, dtype=np.float16, count=shape.numel())
        return torch.from_numpy(x).view(shape), target

    def close(self):
        self.file.close()


class Cache:
    def __init__(self, directory):
        self.root = Path(directory)
        self.index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        self.signature = self.index["signature"]
        # Original single-layer v2 caches always used utterance normalization.
        self.signature.setdefault("feature_norm", "utterance")
        self.paths = set(self.index["clean_paths"])

    def check(self, signature, task, excluded):
        if self.signature != {"feature_norm": "utterance", **signature}:
            raise ValueError("Cache mismatch: check encoder, layer, normalization, PLC option and format")
        if self.index["task"] not in ("both", task):
            raise ValueError(f"Cache does not contain {task} targets")
        if self.paths.intersection(excluded):
            raise ValueError("Clean audio path shared between splits")

    def parts(self, rng=None):
        files = self.index["files"].copy()
        if rng is not None:
            rng.shuffle(files)
        for name in files:
            yield torch.load(self.root / name, map_location="cpu", weights_only=True)
