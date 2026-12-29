"""Frozen noisy speech probes using the existing SUPERB labels and GAP mixer."""
import argparse
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import editdistance
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .features import add_layer_option, feature_spec, features, layer_weights, load_encoder, make_head
from .protocol import CONFIG, SNR, SEED, TASKS
from .gap import GapView
from .frozen_test import load_test
from loaders.duration import DurationBudget
from .cache import write_json


ROOT = Path(os.environ.get("DATASETS", "/hpc_stor03/sjtu_home/yiwei.guo/datasets"))
DS = Path("../reference/s3prl/s3prl/downstream")



def records(task, smoke):
    rng = random.Random(SEED)
    groups = [[], []]
    if task == "pr":
        lex = {}
        for file in sorted((DS / "ctc/lexicon").glob("*g2p.txt")):
            for line in file.read_text().splitlines():
                if line.strip():
                    word, *phones = line.split()
                    lex.setdefault(word, phones)
        labels = ["<blank>"] + sorted({p for seq in lex.values() for p in seq})
        index = {p: i for i, p in enumerate(labels)}
        for i, split in enumerate(("train-clean-100", "test-clean")):
            rows = []
            for f in sorted((ROOT / "LibriSpeech" / split).glob("*/*/*.trans.txt")):
                for line in f.read_text().splitlines():
                    uid, *words = line.split()
                    rows.append((f.with_name(uid + ".flac"), words))
            rng.shuffle(rows)
            for path, words in rows:
                groups[i].append((path, [index[p] for w in words for p in lex[w]]))
                if smoke and len(groups[i]) == 2:
                    break
    elif task == "sid":
        vox = ROOT / "VoxCeleb1"
        paths = {}
        for s in ("dev", "test"):
            for line in (vox / s / "wav.scp").read_text().splitlines():
                uid = line.split()[0]
                paths[uid] = vox / "dev_test_split" / s / "wav" / uid
        speakers = defaultdict(lambda: [[], [], []])
        for line in (DS / "voxceleb1/veri_test_class.txt").read_text().splitlines():
            split, uid = line.split()
            speakers[uid.split("/")[0]][int(split)-1].append(paths[uid])
        labels = sorted(speakers)
        for y, name in enumerate(labels):
            train, _, test = speakers[name]
            rng.shuffle(train)
            for i, subset in enumerate((train, test)):
                groups[i].extend((p, y) for p in subset)
    else:
        labels = ["ang", "hap", "neu", "sad"]
        for s in ("train", "test"):
            f = DS / "emotion/meta_data/Session1" / (s + "_meta_data.json")
            for r in json.loads(f.read_text())["meta_data"]:
                i = int(s == "test")  # Session1 test; all other sessions train.
                groups[i].append((ROOT / "IEMOCAP_full_release" / r["path"], labels.index(r["label"])))
    for g in groups:
        rng.shuffle(g)
        if smoke:
            del g[2:]
        if not g:
            raise ValueError("Empty probe split")
    ids = [p for g in groups for p, _ in g]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicated speech path")
    return labels, groups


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


@torch.no_grad()
def encode(model, task, rows, split, dest, args):
    gap = GapView("train", SNR, SEED) if split == "train" else None
    disk = task == "pr" and args.layer == "weighted"
    data = FrameStore(dest.parent) if disk else []
    lengths = []
    with dest.open("w") as log:
        for p, y in rows:
            uid = str(p.relative_to(ROOT))
            if split == "test_assets":
                wave, meta = load_test(args, task, p, uid, y)
                x = torch.from_numpy(wave)
            else:
                x, _, meta = gap.render(p, uid, 0)
            if len(x) != meta["length"]:
                raise ValueError(f"Unexpected crop: {uid}")
            print(json.dumps(dict(meta, target=y)), file=log)
            lengths.append(len(x))
            z = features(model, x.to(args.device), pool=task != "pr").half().cpu()
            if not torch.isfinite(z).all():
                raise ValueError(f"Non-finite features: {uid}")
            data.append((z, y))
    return data, lengths


@torch.no_grad()
def evaluate(head, rows, device, task):
    if task == "pr":
        errors = total = 0
        for z, ref in rows:
            seq = head(z.to(device).float()).argmax(-1).unique_consecutive()
            errors += editdistance.eval([i for i in seq.tolist() if i], ref)
            total += len(ref)
        return {"per": errors / total}
    hits = defaultdict(list)
    for start in range(0, len(rows), 256):
        z, y = zip(*rows[start:start+256])
        pred = head(torch.stack(z).to(device).float()).argmax(-1).tolist()
        for h, r in zip(pred, y):
            hits[r].append(h == r)
    return {"accuracy": sum(map(sum, hits.values())) / len(rows),
            "uar": float(np.mean([np.mean(v) for v in hits.values()]))}


def run(model, task, args):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = args.device
    out = args.out / task
    out.mkdir(parents=True)
    labels, groups = records(task, args.smoke)
    if not args.smoke and [len(g) for g in groups] != [TASKS[task]["train"], TASKS[task]["test"]]:
        raise ValueError(f"Unexpected {task} split size")
    write_json(out / "labels.json", labels)
    train, lengths = encode(model, task, groups[0], "train", out / "train.jsonl", args)
    spec = feature_spec(model)
    head = make_head(spec, len(labels)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=CONFIG['learning_rate'])
    budget = DurationBudget.load()
    steps = 2 if args.smoke else TASKS[task]["steps"]
    examples = seen = 0
    with (out / "batches.jsonl").open("w") as batches:
        for step, batch in enumerate(budget.iter_batches(lengths, rng, steps), 1):
            examples += len(batch)
            samples = sum(lengths[i] for i in batch)
            seen += samples
            seconds = samples / 16000
            print(json.dumps(dict(rows=batch, seconds=seconds)), file=batches)
            z, y = zip(*(train[i] for i in batch))
            opt.zero_grad(set_to_none=True)
            if task == "pr":
                # Mix before padding to avoid expanding 25 layers to the longest item.
                flat = head(torch.cat(z).to(device, dtype=torch.float32))
                logits = pad_sequence(flat.split([len(x) for x in z]))
                loss = F.ctc_loss(logits.log_softmax(-1), torch.tensor([i for r in y for i in r], device=device),
                                  torch.tensor(list(map(len, z))), torch.tensor(list(map(len, y))), zero_infinity=True)
            else:
                loss = F.cross_entropy(head(torch.stack(z).float().to(device)), torch.tensor(y, device=device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{task} loss at {step}")
            loss.backward()
            opt.step()
    if isinstance(train, FrameStore):
        train.close()
    del train
    torch.save(head.state_dict(), out / "last.pt")
    test, _ = encode(model, task, groups[1], "test_assets", out / "test.jsonl", args)
    metrics = evaluate(head, test, device, task)
    if isinstance(test, FrameStore):
        test.close()
    print(task, "test", step, metrics, flush=True)
    write_json(out / "results.json", dict(task=task, **spec, layer_weights=layer_weights({task: head}), encoder=str(args.encoder),
               smoke=args.smoke, steps=step, selection="last", sizes=dict(train=len(groups[0]), test=len(groups[1])),
               seed=args.seed, snr=args.snr, train_views=len(lengths),
               examples_seen=examples, max_seconds=budget.max_seconds,
               bucket_seconds=budget.bucket_seconds,
               hours_seen=seen / 57600000,
               test=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("out", type=Path)
    add_layer_option(parser)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--test-root", default="../data/probe_test")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=["pr", "sid", "er"], default=["pr", "sid", "er"])
    parser.set_defaults(snr=SNR, seed=SEED)
    args = parser.parse_args()
    model = load_encoder(args.encoder, args.layer, args.device)
    for task in args.tasks:
        run(model, task, args)
