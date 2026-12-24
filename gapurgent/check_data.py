"""Decode one file per source, then exercise both stages' batch contracts."""
from collections import Counter
from pathlib import Path
import torch
import yaml
from loaders.pipeline import Dataset, read_clip

for split in ("validation","train"):
    seen = set()
    counts = Counter()
    with open(f"../data/{split}.tsv") as f:
        for line in f:
            kind, name, uri = line.rstrip().split("\t",2)
            counts[kind] += 1
            if name not in seen:
                x,sr = read_clip(uri)
                assert torch.isfinite(x).all() and x.numel() and sr>0, uri
                print(split,name,x.shape,sr,flush=True)
                seen.add(name)
    print(counts)
    assert len(seen)==21, seen

for stage, pipeline in [(s,p) for s in ("dewavlm","postnet") for p in ("urgent","dream")]:
    cfg = yaml.safe_load(Path(f"configs/d14_{stage}.yaml").read_text())
    for split in ("validation","train"):
        opts = dict(cfg[split+"_dataset"], pipeline=pipeline)
        ds = Dataset(**opts)
        loader = torch.utils.data.DataLoader(ds,batch_size=2,num_workers=2)
        for n,(x,y,info) in enumerate(loader):
            assert x.shape == y.shape == (2,1,cfg["samplerate"]*4)
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            if n==2:
                break
        print(pipeline,stage,split,x.shape,flush=True)
