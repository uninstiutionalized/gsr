"""Deterministic PR, SID and ER data splits shared by training and test preparation."""
import json
import os
from pathlib import Path
import random
from collections import defaultdict

from .protocol import SEED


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
