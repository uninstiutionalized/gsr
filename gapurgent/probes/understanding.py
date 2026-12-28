"""Small noisy L24 probes using the existing SUPERB labels and GAP mixer."""
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import editdistance
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from models.wavlm.feature_extractor_plc import WavLM_feat
from .gap import GapView, SPLITS
from .frozen_test import load_test
from loaders.duration import DEFAULT, DurationBudget
from .cache import write_json


ROOT = Path(os.environ.get("DATASETS", "/hpc_stor03/sjtu_home/yiwei.guo/datasets"))
DS = Path("../reference/s3prl/s3prl/downstream")



def records(task, smoke):
    rng = random.Random(34)
    groups = [[], [], []]
    if task == "pr":
        lex = {}
        for file in sorted((DS / "ctc/lexicon").glob("*g2p.txt")):
            for line in file.read_text().splitlines():
                if line.strip():
                    word, *phones = line.split()
                    lex.setdefault(word, phones)
        labels = ["<blank>"] + sorted({p for seq in lex.values() for p in seq})
        index = {p: i for i, p in enumerate(labels)}
        for i, split in enumerate(("train-clean-100", "dev-clean", "test-clean")):
            rows = []
            for f in sorted((ROOT / "LibriSpeech" / split).glob("*/*/*.trans.txt")):
                for line in f.read_text().splitlines():
                    uid, *words = line.split()
                    rows.append((f.with_name(uid + ".flac"), words))
            rng.shuffle(rows)
            seconds = 0
            for path, words in rows:
                groups[i].append((path, [index[p] for w in words for p in lex[w]]))
                if smoke and len(groups[i]) == 2:
                    break
                if i == 0:
                    seconds += sf.info(path).duration
                    if seconds >= 36000:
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
            train, dev, test = speakers[name]
            rng.shuffle(train)
            for i, subset in enumerate((train[:10], dev, test)):
                groups[i].extend((p, y) for p in subset)
    else:
        labels = ["ang", "hap", "neu", "sad"]
        for s in ("train", "test"):
            f = DS / "emotion/meta_data/Session1" / (s + "_meta_data.json")
            for r in json.loads(f.read_text())["meta_data"]:
                # Hold out Session2 for selection; Session1 only for testing.
                i = 2 if s == "test" else int(r["path"].startswith("Session2/"))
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


@torch.no_grad()
def encode(model, task, rows, split, dest, args):
    gap = GapView(split, args.snr, args.seed)
    data = []
    lengths = []
    with dest.open("w") as log:
        for view in range(2 if split == "train" else 1):
            for p, y in rows:
                uid = str(p.relative_to(ROOT))
                if split == "test_assets":
                    wave, meta = load_test(args, task, p, uid, y)
                    x = torch.from_numpy(wave)
                else:
                    x, _, meta = gap.render(p, uid, view)
                if len(x) != meta["length"]:
                    raise ValueError(f"Unexpected crop: {uid}")
                print(json.dumps(dict(meta, target=y)), file=log)
                lengths.append(len(x))
                z = model(x[None].to(args.device), mask=False)[0]
                if task != "pr":
                    z = z.mean(0)
                data.append((z.cpu().half(), y))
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
    torch.manual_seed(34)
    rng = random.Random(34)
    device = args.device
    out = args.out / task
    out.mkdir(parents=True)
    labels, groups = records(task, args.smoke)
    write_json(out / "labels.json", labels)
    encoded = [encode(model, task, rows, split, out / (split + ".jsonl"), args)
               for rows, split in zip(groups, SPLITS)]
    train, dev, test = [part[0] for part in encoded]
    head = torch.nn.Linear(model.cfg.encoder_embed_dim, len(labels)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    budget = DurationBudget.load(args.batch_config, args.batch_seconds)
    lengths = encoded[0][1]
    passes = 1 if args.smoke or task == "sid" else 2
    plan = [batch for _ in range(passes) for batch in budget.batches(lengths, rng)]
    steps = len(plan)
    write_json(out / "batches.json", [
        dict(rows=batch, seconds=sum(lengths[i] for i in batch) / 16000)
        for batch in plan])
    best = float("inf")
    for step, batch in enumerate(plan, 1):
        z, y = zip(*(train[i] for i in batch))
        opt.zero_grad(set_to_none=True)
        if task == "pr":
            logits = head(pad_sequence(z).float().to(device))
            loss = F.ctc_loss(logits.log_softmax(-1), torch.tensor([i for r in y for i in r], device=device),
                              torch.tensor(list(map(len, z))), torch.tensor(list(map(len, y))))
        else:
            loss = F.cross_entropy(head(torch.stack(z).float().to(device)), torch.tensor(y, device=device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{task} loss at {step}")
        loss.backward()
        opt.step()
        if step == steps or step % (50 if task == "er" else 250) == 0:
            metrics = evaluate(head, dev, device, task)
            print(task, step, metrics, flush=True)
            score = metrics["per"] if task == "pr" else -metrics["accuracy"]
            if score < best:
                best, selected = score, step
                torch.save(head.state_dict(), out / "best.pt")
    head.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    write_json(out / "results.json", dict(task=task, layer=24, encoder=str(args.encoder),
               smoke=args.smoke, steps=steps, selected=selected, sizes=list(map(len, groups)),
               seed=args.seed, snr=args.snr, train_views=len(train),
               examples_seen=passes * len(train), max_seconds=budget.max_seconds,
               hours_seen=passes * sum(lengths) / 16000 / 3600,
               test=evaluate(head, test, device, task)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-config", type=Path, default=DEFAULT)
    parser.add_argument("--batch-seconds", type=float)
    parser.add_argument("--test-root", default="../data/probe_test")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=["pr", "sid", "er"], default=["pr", "sid", "er"])
    parser.add_argument("--snr", type=int, nargs=2, default=(-5, 15))
    parser.add_argument("--seed", type=int, default=34)
    args = parser.parse_args()
    model = WavLM_feat(args.encoder, output_layer=24, frozen=True).eval().to(args.device)
    for task in args.tasks:
        run(model, task, args)
