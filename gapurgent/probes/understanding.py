"""Frozen noisy speech probes using the existing SUPERB labels and GAP mixer."""
import argparse
import json
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import editdistance
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from loaders.duration import DurationBudget
from .cache import FrameStore, write_json
from .features import add_layer_option, feature_spec, features, layer_weights, load_encoder, make_head
from .frozen_test import load_test
from .gap import GapView
from .protocol import CONFIG, SNR, SEED, TASKS
from .records import ROOT, records
from .training import ProbeRun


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


def predict(head, batch, device, task):
    """Use identical objectives for optimization and held-out loss."""
    z, y = zip(*batch)
    if task == "pr":
        # Mix layers before padding. CTC expects time-major logits.
        lengths = [len(x) for x in z]
        flat = head(torch.cat(z).to(device, dtype=torch.float32))
        logits = pad_sequence(flat.split(lengths))
        loss = F.ctc_loss(logits.log_softmax(-1),
                          torch.tensor([i for ref in y for i in ref], device=device),
                          torch.tensor(lengths), torch.tensor(list(map(len, y))),
                          zero_infinity=True)
    else:
        logits = head(torch.stack(z).to(device, dtype=torch.float32))
        loss = F.cross_entropy(logits, torch.tensor(y, device=device))
    return logits, loss


@torch.no_grad()
def evaluate(head, rows, device, task):
    total_loss = 0.0
    if task == "pr":
        errors = total = 0
        for row in rows:
            logits, loss = predict(head, [row], device, task)
            total_loss += loss.item()
            seq = logits[:, 0].argmax(-1).unique_consecutive().tolist()
            ref = row[1]
            errors += editdistance.eval([i for i in seq if i], ref)
            total += len(ref)
        return {"loss": total_loss / len(rows), "per": errors / total}

    hits = defaultdict(list)
    for start in range(0, len(rows), 256):
        batch = rows[start:start+256]
        logits, loss = predict(head, batch, device, task)
        total_loss += len(batch) * loss.item()
        for h, (_, r) in zip(logits.argmax(-1).tolist(), batch):
            hits[r].append(h == r)
    return {"loss": total_loss / len(rows),
            "accuracy": sum(map(sum, hits.values())) / len(rows),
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
    spec = feature_spec(model)
    head = make_head(spec, len(labels)).to(device)
    budget = DurationBudget.load()
    steps = 2 if args.smoke else TASKS[task]["steps"]
    with ExitStack() as stack:
        def prepare(group, split, filename):
            data, lengths = encode(model, task, group, split, out / filename, args)
            if isinstance(data, FrameStore):
                stack.callback(data.close)
            return data, lengths

        train, lengths = prepare(groups[0], "train", "train.jsonl")
        test, _ = prepare(groups[1], "test_assets", "test.jsonl")
        with ProbeRun(out, {task: head}, CONFIG["learning_rate"], steps) as progress:
            for ids in budget.iter_batches(lengths, rng, steps):
                _, loss = predict(head, [train[i] for i in ids], device, task)
                progress.update({"loss": loss}, sum(lengths[i] for i in ids), rows=ids)
                if progress.validation_due:
                    with progress.evaluating():
                        metrics = evaluate(head, test, device, task)
                    progress.record(metrics)
    torch.save(head.state_dict(), out / "last.pt")
    write_json(out / "results.json", dict(task=task, **spec, layer_weights=layer_weights({task: head}), encoder=str(args.encoder),
               smoke=args.smoke, steps=progress.step, selection="last", sizes=dict(train=len(groups[0]), test=len(groups[1])),
               seed=args.seed, snr=args.snr, train_views=len(lengths),
               examples_seen=progress.examples, max_seconds=budget.max_seconds,
               bucket_seconds=budget.bucket_seconds,
               hours_seen=progress.samples / 57600000,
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
