"""Make a compact GAP simulation fixture with real audio from both splits."""
from pathlib import Path
from collections import Counter
import soundfile as sf
import yaml
from loaders.holdout import is_reserved

for split in ["train","validation"]:
    root = Path("../data")/split/"dns5_fullband"
    root.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    lines = {k:[] for k in ("speech","noise","rir")}
    with open(f"../data/{split}.tsv") as f:
        for line in f:
            k,name,path = line.strip().split("\t",2)
            if name not in ("ears","urgent_dev","dns","rir") or counts[k]>=32:
                continue
            if k != "speech" and is_reserved(k, name, path):
                continue
            sr = sf.info(path).samplerate
            if sr<48000 and k=="speech":
                continue
            uid = f"{k}_{counts[k]}"
            link = root/(uid+Path(path).suffix)
            if link.is_symlink() and str(link.readlink()) != path:
                link.unlink()
            if not link.is_symlink():
                link.symlink_to(path)
            lines[k].append(f"{uid} {sr} {link}\n")
            counts[k]+=1
    sim = yaml.safe_load(Path(f"configs/simulation_{split}.yaml").read_text())
    for k,v in lines.items():
        assert v, k
        scp = root/(k+".scp")
        scp.write_text("".join(v))
        sim[k+"_scps"] = [str(scp)]
    sim["wind_noise_scps"] = []
    sim["prob_wind_noise"] = 0
    Path(f"configs/d14_sim_{split}.yaml").write_text(yaml.safe_dump(sim,sort_keys=False))
    print(split, counts)
for stage in ("predictor","postnet","dewavlm"):
    cfg = yaml.safe_load(Path(f"configs/d14_{stage}_smoke.yaml").read_text())
    for split in ("train","validation"):
        key = split+"_dataset"
        ds = cfg[key]
        cfg[key] = dict(pipeline="urgent",cfg_yaml=f"configs/d14_sim_{split}.yaml",
                        mode=split,default_fs=ds["default_fs"],wav_len=1,
                        random_start=split=="train",num_per_epoch=ds["num_per_epoch"])
    cfg["trainer"]["exp_path"] += "_urgent"
    Path(f"configs/d14_{stage}_urgent.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
