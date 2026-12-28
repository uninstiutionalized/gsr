"""Build split manifests from TRAINING_DATA_MANIFEST.md on d14."""
from pathlib import Path
import csv, json, random, os
import pyarrow.parquet as pq
from loaders.holdout import is_reserved, reserved

raw = Path(os.environ.get("RAW", "/aistor/hpc_stor03/sjtu_home/guanyu.chen/datasets/gap_urgenet_raw")).expanduser()
shared = Path(os.environ.get("SHARED", "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/dream-gsr/configs/manifests"))
out = Path("../data")
out.mkdir(exist_ok=True)
local = raw / "local_prepared"
scores = raw / "gap_dnsmos"
groups = {}

def files(path):
    doc = json.loads(path.read_text())
    return [str(Path(doc["root"]) / f) for f in doc["files"]]

def read_csv(paths):
    for path in sorted(paths):
        with path.open() as f:
            for row in csv.DictReader(f):
                if row.get("archive"):
                    yield str(raw / row["archive"]) + "::" + row["filename"]
                elif "filename" in row:
                    yield row["filename"]
                else:
                    yield str(path.parent / row["file"])

def add(name, paths, kind="speech"):
    paths = list(paths)
    assert paths, name
    missing = {p.split("::")[0] for p in paths if "::" in p}
    missing = {p for p in missing if not Path(p).is_file()}
    good = [p for p in paths if p.split("::")[0] not in missing]
    random.Random(name).shuffle(good)
    if missing: raise FileNotFoundError(sorted(missing)[:5])
    probe = good[:32]
    print(name, len(paths), len(good), "probe", sum(Path(p.split("::")[0]).is_file() for p in probe), len(probe), flush=True)
    groups[name] = (kind,good)

for key in ("dns_read_speech","vctk","libritts"):
    add(key, read_csv([scores / ("libritts/track1" if key=="libritts" else "existing") / (key+".kept.csv")]))
for lang in ("de","en","es","fr","zh-CN-full"):
    add("cv_"+lang,read_csv([scores/"cv19/track1"/(lang+".kept.csv")]))
for lang in ("german","french","spanish"):
    add(lang,read_csv((scores/"mls_hq").glob(lang+"_*.kept.csv")))
add("ears",files(local/"ears_flac/train.json"))
for k in ("nnces","seniortalk"):
    add(k,read_csv([local/"dpcrn_dns3/audio"/k/"manifest.csv"]))
add("esd",files(shared/"dnsmos_filtered/esd.json"))
def vocalset():
    import pyarrow as pa
    from concurrent.futures import ThreadPoolExecutor
    root = raw / "vocalset_hf_1_2"
    dest = out/"vocalset"
    dest.mkdir(exist_ok=True)
    def extract(shard):
        source = pq.ParquetFile(pa.BufferReader(shard.read_bytes()))
        paths = [dest/f"{shard.stem}_{i}.audio" for i in range(source.metadata.num_rows)]
        start = 0
        for group in range(source.num_row_groups):
            end = start + source.metadata.row_group(group).num_rows
            targets = paths[start:end]
            if not all(p.exists() and p.stat().st_size for p in targets):
                rows = source.read_row_group(group, columns=["audio.bytes"], use_threads=False)
                for p,row in zip(targets,rows.to_pylist()):
                    tmp = p.with_suffix(".tmp")
                    tmp.write_bytes(row["audio"]["bytes"])
                    tmp.replace(p)
            start = end
            print(shard.name, end, flush=True)
        return [str(p.resolve()) for p in paths]
    shards = [root/line.split()[0] for line in (root/"SHARDS.tsv").read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for paths in pool.map(extract,shards):
            yield from paths

add("fma",files(local/"fma_medium_30s_scnet/training.json"),"noise")
add("dns",files(shared/"dns_noise.json"),"noise")
add("wham",files(local/"wham16/train.json"),"noise")
add("fsd",sorted(set(files(shared/"fsd50k_train.json")) & set(files(shared/"fsd50k_no_human_voice.json"))),"noise")
add("rir",files(shared/"dns_rir.json"),"rir")

def validation_speech():
    base = Path(os.environ.get("DATASETS", "/hpc_stor03/sjtu_home/yiwei.guo/datasets"))
    root = Path(os.environ.get("URGENT_TRAIN", base / "urgent26_track1_universal_se/urgent26_track2_se_dataset"))
    paths = [str(root / row.split(maxsplit=1)[1]) for row in
             (root / "data/validation/spk1.scp").read_text().splitlines() if row.strip()]
    if len(set(paths)) != len(paths) or len(paths) < 1000:
        raise ValueError("Expected distinct URGENT validation references")
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return paths


def save():
    validation = validation_speech()
    # Split first so that reserving assets never shifts validation membership.
    held = []
    for name, (kind, paths) in groups.items():
        if kind == "speech":
            continue
        n = min(80, len(paths) // 10)
        for i, path in enumerate(paths):
            if is_reserved(kind, name, path):
                if i < n:
                    raise ValueError(f"Test asset in validation: {path}")
                held.append((kind, name, path))
    if len(held) != len(reserved()) or len(set(held)) != len(held):
        raise ValueError(f"Expected {len(reserved())} distinct test assets, found {len(held)}")
    with (out / "test_assets.tsv.tmp").open("w") as f:
        for row in sorted(held):
            print(*row, sep="\t", file=f)
    Path(f.name).replace(out / "test_assets.tsv")
    for split in ("train","validation"):
        with (out/(split+".tsv.tmp")).open("w") as f:
            for name,(kind,paths) in groups.items():
                n = 0 if kind == "speech" else min(80, len(paths)//10)
                for path in (paths[:n] if split=="validation" else paths[n:]):
                    if kind != "speech" and is_reserved(kind, name, path):
                        continue
                    print(kind,name,path,sep="\t",file=f)
            if split == "validation":
                for path in validation:
                    print("speech", "urgent_dev", path, sep="\t", file=f)
        fpath = Path(f.name)
        fpath.replace(out/(split+".tsv"))
add("vocalset",vocalset())
save()
