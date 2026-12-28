"""Train and evaluate independent linear probes on frozen degraded speech."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from .cache import Cache, extract, write_json


def tasks(name):
    return ("f0", "mel") if name == "both" else (name,)


def head(name, dim):
    return nn.Linear(dim, 2 if name == "f0" else 80)


def loss(name, pred, target):
    if name == "mel":
        return F.l1_loss(pred, target)
    voiced = target[:, 1]
    errors = (pred[:, 0] - target[:, 0]).abs()
    pitch_loss = (errors * voiced).sum() / voiced.sum().clamp_min(1)
    return pitch_loss + F.binary_cross_entropy_with_logits(pred[:, 1], voiced)


def add_metrics(sums, pred, data):
    sums["frames"] += len(data["z"])
    if "mel" in pred:
        sums["mel"] += (pred["mel"] - data["mel"]).abs().mean(1).sum().item()
        sums["input"] += data["input_mae"].sum().item()
    if "f0" in pred:
        out, ref = pred["f0"], data["f0"]
        voiced = ref[:, 1].bool()
        sums["voiced"] += voiced.sum().item()
        sums["errors"] += ((out[:, 1] >= 0) != voiced).sum().item()
        sums["bce"] += F.binary_cross_entropy_with_logits(out[:, 1], ref[:, 1], reduction="sum").item()
        # Score every reference-voiced frame, including those predicted unvoiced.
        sums["octaves"] += (out[voiced, 0] - ref[voiced, 0]).abs().sum().item()


def summarize(sums):
    count = sums["frames"]
    result = {"frames": count}
    if "mel" in sums:
        result.update(mel_mae=sums["mel"] / count, input_mel_mae=sums["input"] / count)
    if "voiced" in sums:
        n = sums["voiced"]
        result.update(voiced_frames=n, vuv_error_pct=100 * sums["errors"] / count,
                      f0_mae_cents=1200 * sums["octaves"] / n if n else None,
                      f0_loss=sums["bce"] / count + sums["octaves"] / n if n else None)
    return result


@torch.no_grad()
def evaluate(models, cache, device, breakdown=True):
    total = defaultdict(int)
    groups = defaultdict(lambda: defaultdict(int))
    for data in cache.parts():
        segments = data.pop("segments")
        z = data["z"].to(device, dtype=torch.float32)
        pred = {name: model(z).cpu() for name, model in models.items()}
        add_metrics(total, pred, data)
        if breakdown:
            start = 0
            for _, group, length in segments:
                sl = slice(start, start + length)
                add_metrics(groups[group], {k: v[sl] for k, v in pred.items()},
                            {k: v[sl] for k, v in data.items()})
                start += length
    return {"overall": summarize(total), "by_condition": {k: summarize(v) for k, v in groups.items()}}


def train(args):
    train_set, dev = Cache(args.train), Cache(args.dev)
    signature = train_set.signature
    train_set.check(signature, args.task, set())
    dev.check(signature, args.task, train_set.paths)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    heads = {name: head(name, signature["dim"]).to(args.device) for name in tasks(args.task)}
    opt = torch.optim.Adam([p for m in heads.values() for p in m.parameters()], lr=args.lr)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    best = {}
    write_json(out / "config.json", {k: v if not isinstance(v, Path) else str(v.resolve())
                                     for k, v in vars(args).items() if k != "func"})
    step = seen_frames = seen_views = 0
    for epoch in range(1, (args.max_steps or args.epochs) + 1):
        for data in train_set.parts(rng):
            seen_views += len(data["segments"])
            order = torch.randperm(len(data["z"]))
            for idx in order.split(args.batch_frames):
                z = data["z"][idx].to(args.device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                objective = sum(loss(k, m(z), data[k][idx].to(args.device)) for k, m in heads.items())
                objective.backward()
                opt.step()
                step += 1
                seen_frames += len(idx)
                if step == args.max_steps:
                    break
            if step == args.max_steps:
                break
        metrics = evaluate(heads, dev, args.device, breakdown=False)["overall"]
        if "f0" in heads and metrics["voiced_frames"] == 0:
            raise ValueError("No voiced frames on dev, cannot select an F0 checkpoint")
        row = json.dumps(dict(epoch=epoch, step=step, **metrics), allow_nan=False)
        print(row, flush=True)
        with (out / "dev.jsonl").open("a", encoding="utf-8") as fp:
            print(row, file=fp)
        for k, m in heads.items():
            score = metrics["mel_mae" if k == "mel" else "f0_loss"]
            if k not in best or score < best[k]["score"]:
                best[k] = dict(epoch=epoch, step=step, score=score)
                torch.save(m.state_dict(), out / f"best_{k}.pt")
        write_json(out / "best.json", best)
        if step == args.max_steps:
            break
    write_json(out / "run.json", dict(signature=signature, task=args.task,
               steps=step, frames_seen=seen_frames, frame_hours=seen_frames / 50 / 3600,
               distinct_recordings=len(train_set.paths), cached_views=train_set.index["count"],
               views_seen=seen_views if args.max_steps is None else None,
               excluded=sorted(train_set.paths | dev.paths), best=best))


def test(args):
    cache = Cache(args.data)
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    cache.check(run["signature"], run["task"], run["excluded"])
    models = {}
    for name in tasks(run["task"]):
        model = head(name, run["signature"]["dim"])
        model.load_state_dict(torch.load(args.run / f"best_{name}.pt", map_location="cpu",
                                         weights_only=True))
        models[name] = model.to(args.device).eval()
    report = evaluate(models, cache, args.device)
    report.update(signature=run["signature"], best=run["best"], data=str(args.data.resolve()),
                  utterances=cache.index["count"], skipped=cache.index["skipped"])
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, func, paths in (("extract", extract, ["pairs", "encoder", "out"]),
                              ("train", train, ["train", "dev", "out"]),
                              ("test", test, ["run", "data"])):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        for key in paths:
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name != "test":
            p.add_argument("--task", choices=("f0", "mel", "both"), default="both")
        if name == "extract":
            p.add_argument("--root", type=Path, help="Base for relative paths in SCP or TSV")
            p.add_argument("--layer", type=positive, default=24)
            p.add_argument("--plc", action="store_true", help="Use GAP packet loss masking")
            p.add_argument("--skip-invalid", action="store_true",
                           help="Log silent, mismatched or unreadable pairs to skipped.jsonl")
            p.add_argument("--workers", type=int, default=0)
            p.add_argument("--gap-split", choices=("train", "validation"))
            p.add_argument("--snr", type=int, nargs=2, default=(-5, 15))
            p.add_argument("--seed", type=int, default=34)
            p.add_argument("--hours", type=positive, help="Seeded URGENT subset using speech_length.scp")
            p.add_argument("--limit", type=positive, help="First N pairs for a smoke run")
        elif name == "train":
            p.add_argument("--max-steps", type=positive, help="Override epoch budget")
            p.add_argument("--epochs", type=positive, default=10)
            p.add_argument("--batch-frames", type=positive, default=2048)
            p.add_argument("--lr", type=float, default=0.001)
            p.add_argument("--seed", type=int, default=34)
        else:
            p.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
