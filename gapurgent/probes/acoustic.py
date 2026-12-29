"""Train and evaluate independent linear probes on frozen degraded speech."""
import argparse
import json
import random
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from loaders.duration import DEFAULT, DurationBudget
from .cache import Cache, extract, write_json
from .features import add_layer_option, extraction_info, layer_weights, make_head
from .online import AcousticViews
from .training import ProbeRun


def tasks(name):
    return ("f0", "mel") if name == "both" else (name,)


def head(name, spec):
    return make_head(spec, 2 if name == "f0" else 80)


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
        data.pop("samples", None)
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
    return {"layer_weights": layer_weights(models), "overall": summarize(total), "by_condition": {k: summarize(v) for k, v in groups.items()}}


def utterance_batches(parts, budget, rng):
    # Limit RAM to a few shards. Each slice spans exactly one complete utterance.
    parts = iter(parts)
    while block := list(islice(parts, budget.buffer_shards)):
        spans, lengths = [], []
        for part in block:
            pos = 0
            for i, (uid, _, frames) in enumerate(part["segments"]):
                spans.append((part, slice(pos, pos + frames), uid))
                lengths.append(part["samples"][i])
                pos += frames
            if pos != len(part["z"]):
                raise ValueError("Cache segment lengths disagree")
        for ids in budget.batches(lengths, rng):
            selected = [spans[i] for i in ids]
            keys = set(block[0]) - {"segments", "samples"}
            batch = {k: torch.cat([part[k][sl] for part, sl, _ in selected]) for k in keys}
            yield batch, [row[2] for row in selected], sum(lengths[i] for i in ids)


def train(args):
    monitor_test = args.monitor_test is not None
    train_set, monitor = Cache(args.train), Cache(args.monitor_test or args.dev)
    if args.fixed_budget:
        from .protocol import CONFIG, SEED, TASKS
        spec = TASKS["acoustic"]
        if len(train_set.paths) != spec["train"] or monitor.index["count"] != spec["test"]:
            raise ValueError("Unexpected acoustic split size")
        args.max_steps = spec["steps"]
        args.seed, args.lr = SEED, CONFIG["learning_rate"]
    signature = train_set.signature
    if signature.get("version") != 2:
        raise ValueError("Re-extract full utterances with sample counts before training")
    train_set.check(signature, args.task, set(), training=True)
    monitor.check(signature, args.task, train_set.paths)
    online = AcousticViews(train_set, args.device) if train_set.targets_only else None
    mode = extraction_info(online is not None, args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    heads = {name: head(name, signature).to(args.device) for name in tasks(args.task)}
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    best = {}
    write_json(out / "config.json", {k: v if not isinstance(v, Path) else str(v.resolve())
                                     for k, v in vars(args).items() if k != "func"})
    budget = DurationBudget.load(args.batch_config, args.batch_seconds)
    if args.fixed_budget and budget != DurationBudget.load():
        raise ValueError("Fixed-budget training requires the default duration budget")

    def monitor_step(epoch, final):
        with progress.evaluating():
            report = evaluate(heads, monitor, args.device, breakdown=monitor_test and final)
        metrics = report["overall"]
        if "f0" in heads and metrics["voiced_frames"] == 0:
            raise ValueError("No voiced frames in monitoring data")
        values = dict(metrics)
        if "mel" in heads:
            values["mel_loss"] = metrics["mel_mae"]
        values["loss"] = sum(values[f"{name}_loss"] for name in heads)
        progress.record(values, "test" if monitor_test else "dev", epoch=epoch)
        if monitor_test and final:
            report.update(**mode, signature=signature, selection="last", best={}, data=str(args.monitor_test.resolve()),
                          utterances=monitor.index["count"], skipped=monitor.index["skipped"])
            write_json(out / "results.json", report)
        elif not monitor_test:
            for k, m in heads.items():
                score = metrics["mel_mae" if k == "mel" else "f0_loss"]
                if k not in best or score < best[k]["score"]:
                    best[k] = dict(epoch=epoch, step=progress.step, score=score)
                    torch.save(m.state_dict(), out / f"best_{k}.pt")
            write_json(out / "best.json", best)

    seen_frames = 0
    with ProbeRun(out, heads, args.lr, args.max_steps) as progress:
        for epoch in range(1, (args.max_steps or args.epochs) + 1):
            batches = (online.batches(budget, rng, args.workers) if online else
                       utterance_batches(train_set.parts(rng), budget, rng))
            for data, ids, samples in batches:
                z = data["z"].to(args.device, dtype=torch.float32)
                losses = {f"{k}_loss": loss(k, m(z), data[k].to(args.device))
                          for k, m in heads.items()}
                progress.update(losses, samples, epoch=epoch, ids=ids)
                seen_frames += len(z)
                if progress.validation_due:
                    monitor_step(epoch, progress.step == args.max_steps)
                if progress.step == args.max_steps:
                    break
            if not args.max_steps:
                monitor_step(epoch, epoch == args.epochs)
            elif progress.step == args.max_steps:
                break
    if monitor_test:
        for k, m in heads.items():
            torch.save(m.state_dict(), out / f"last_{k}.pt")
    excluded = train_set.paths if monitor_test else train_set.paths | monitor.paths
    write_json(out / "run.json", dict(**mode, signature=signature, task=args.task,
               selection="last" if monitor_test else "dev",
               steps=progress.step, frames_seen=seen_frames, frame_hours=seen_frames / 50 / 3600,
               distinct_recordings=len(train_set.paths), cached_views=0 if online else train_set.index["count"],
               views_seen=progress.examples, hours_seen=progress.samples / 57600000, max_seconds=budget.max_seconds,
               bucket_seconds=budget.bucket_seconds,
               excluded=sorted(excluded), best=best))


def test(args):
    cache = Cache(args.data)
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    cache.check(run["signature"], run["task"], run["excluded"])
    models = {}
    prefix = "last" if run.get("selection") == "last" else "best"
    for name in tasks(run["task"]):
        model = head(name, run["signature"])
        model.load_state_dict(torch.load(args.run / f"{prefix}_{name}.pt", map_location="cpu",
                                         weights_only=True))
        models[name] = model.to(args.device).eval()
    report = evaluate(models, cache, args.device)
    report.update({key: run[key] for key in ("train_extraction", "train_encoder_dtype") if key in run})
    report.update(signature=run["signature"], selection=run.get("selection", "dev"), best=run["best"], data=str(args.data.resolve()),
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
                              ("train", train, ["train", "out"]),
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
            add_layer_option(p)
            p.add_argument("--plc", action="store_true", help="Use GAP packet loss masking")
            p.add_argument("--skip-invalid", action="store_true",
                           help="Log silent, mismatched or unreadable pairs to skipped.jsonl")
            p.add_argument("--workers", type=int, default=0)
            p.add_argument("--protocol-train", action="store_true")
            p.add_argument("--gap-split", choices=("train", "validation"))
            p.add_argument("--snr", type=int, nargs=2, default=(-5, 15))
            p.add_argument("--seed", type=int, default=34)
            p.add_argument("--hours", type=positive, help="Seeded URGENT subset using speech_length.scp")
            p.add_argument("--limit", type=positive, help="First N pairs for a smoke run")
        elif name == "train":
            p.add_argument("--workers", type=int, default=4, help="Online GAP audio workers")
            monitor = p.add_mutually_exclusive_group(required=True)
            monitor.add_argument("--monitor-test", type=Path, help="Log test; always use last update")
            monitor.add_argument("--dev", type=Path, help="Legacy separate development-set selection")
            p.add_argument("--fixed-budget", action="store_true")
            p.add_argument("--max-steps", type=positive, help="Override epoch budget")
            p.add_argument("--epochs", type=positive, default=10)
            p.add_argument("--batch-config", type=Path, default=DEFAULT)
            p.add_argument("--batch-seconds", type=float)
            p.add_argument("--lr", type=float, default=0.001)
            p.add_argument("--seed", type=int, default=34)
        else:
            p.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
