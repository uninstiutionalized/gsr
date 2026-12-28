"""Select GAP simulation or Dream-GSR v2 from each dataset section."""
from collections import defaultdict
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import random
import tarfile
import soundfile as sf
import torch
from loaders.holdout import is_reserved
from loaders.dataloader import URGENT3Dataset
from online_degrade_pairs.audio_file_dataset import AudioFileDataset, load_audio
from online_degrade_pairs.audio_degrader_v2 import AudioDegraderV2
from online_degrade_pairs.degradation_policy_v2 import DegradationPolicyV2
from online_degrade_pairs.weighted_file_pool import WeightedFilePool


def Dataset(pipeline="urgent", **kwargs):
    if pipeline == "urgent" and "manifest" in kwargs:
        return ManifestUrgent(**kwargs)
    if pipeline == "urgent":
        return URGENT3Dataset(**kwargs)
    if pipeline == "dream":
        return DreamPairs(**kwargs)
    raise ValueError(f"Unknown pipeline: {pipeline}")


@lru_cache(maxsize=64)
def tar_index(path):
    # Cache TAR offsets across workers and epochs, invalidating on file changes.
    src = Path(path)
    st = src.stat()
    cache = Path("../data/tar_index")
    cache.mkdir(parents=True,exist_ok=True)
    key = f"{st.st_dev}-{st.st_ino}-{st.st_size}-{st.st_mtime_ns}"
    index = cache / (key + ".json")
    if index.exists():
        return json.loads(index.read_text())
    with tarfile.open(path, "r:") as archive:
        offsets = {x.name.lstrip("./"): (x.offset_data, x.size)
                for x in archive if x.isfile()}
    tmp = index.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(offsets))
    tmp.replace(index)
    return offsets


def archive_stream(uri):
    path, member = uri.split("::", 1)
    if path.endswith(".tar"):
        offset, size = tar_index(path)[member.lstrip("./")]
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(size)
    else:
        with tarfile.open(path) as archive:
            data = archive.extractfile(member).read()
    return io.BytesIO(data)


def read_clip(uri):
    if "::" not in uri:
        return load_audio(uri)
    x, sr = sf.read(archive_stream(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(x.T.copy()), sr


def catalog(manifest, sources):
    files = []
    pools = defaultdict(list)
    with open(manifest) as f:
        for line in f:
            kind, name, path = line.rstrip("\n").split("\t", 2)
            if kind == "speech":
                if not sources or name in sources:
                    files.append(path)
            elif not is_reserved(kind, name, path):  # Also protect older full manifests.
                pools[kind,name].append(path)
    if not files:
        raise ValueError(f"No speech in {manifest}")
    return files, pools


class DreamPairs(AudioFileDataset):
    def __init__(self, manifest, policy, default_fs, wav_len, num_per_epoch,
                 mode, seed=42, sources=None, paired_views=False):
        self.paired_views = paired_views and mode == 'train'
        self.files, pools = catalog(manifest, sources)
        def pool(kind):
            return WeightedFilePool([(name,paths,len(paths))
                    for (k,name),paths in pools.items() if k == kind])
        self.random_crop = mode == "train"
        self.sample_rate = default_fs
        self.sample_size = int(wav_len * default_fs)
        self.audio_channels = 1
        self.normalize = True
        self.variable_length = False
        self.max_load_attempts = 4 if self.random_crop else 1
        self.num = num_per_epoch
        self.seed = seed
        self.epoch = 0
        self.degrader = AudioDegraderV2(
            policy=DegradationPolicyV2.from_yaml(policy, seed=seed, deterministic=not self.random_crop),
            sample_rate=default_fs, noise_pool=pool("noise"), rir_pool=pool("rir"))
        self.sample_data_per_epoch()

    def __len__(self):
        return self.num

    def sample_data_per_epoch(self):
        rng = random.Random(self.seed + self.epoch)
        population = range(len(self.files))
        if self.random_crop:
            self.indices = rng.choices(population, k=self.num)
        else:
            self.num = min(self.num, len(population))
            self.indices = rng.sample(population, self.num)
        self.epoch += 1

    def __getitem__(self, index):
        item = super().__getitem__(self.indices[index])
        clean = item["clean"]
        meta = item["metadata"]
        options = dict(original_sample_rate=meta["original_sample_rate"], sample_key=meta["path"])
        info = {"id": f"utt_{index}", "fs": self.sample_rate, "speech": meta["path"]}
        noisy = self.degrader.degrade(clean, **options)
        if self.paired_views:
            # Resample the degradation plan, never the speech crop.
            info["second_view"] = self.degrader.degrade(clean, **options)
        return noisy, clean, info

    reader = staticmethod(read_clip)


class ManifestUrgent(URGENT3Dataset):
    """Use GAP simulation with D14 sources, including compressed speech."""
    def __init__(self, manifest, default_fs, wav_len, num_per_epoch, mode,
                 policy=None, sources=None, seed=42, snr_range=(-5,15), cfg_yaml=None):
        from omegaconf import OmegaConf
        self.config = OmegaConf.load(cfg_yaml or f"configs/d14_sim_{mode}.yaml")
        self.default_fs = default_fs
        self.mode = mode
        self.wav_len = wav_len
        self.num_per_epoch = num_per_epoch
        self.random_start = mode == "train"
        self.snr_range = snr_range
        self.seed = seed
        self.epoch = 0
        self.files, self.assets = catalog(manifest, sources)
        self.augmentations = list(self.config.augmentations)
        weights = [v.weight for v in self.config.augmentations.values()]
        self.weight_augmentations = [w/sum(weights) for w in weights]
        self.sample_data_per_epoch()

    def sample_data_per_epoch(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        if self.random_start:
            speech = rng.choices(self.files, k=self.num_per_epoch)
        else:
            speech = rng.sample(self.files, min(len(self.files), self.num_per_epoch))
        self.speech_dic = [dict(id=f"utt_{i}", uid=f"utt_{i}", path=p)
                           for i,p in enumerate(speech)]
        self.noise_dic, self.rir_dic = {}, {}
        for (kind, name),paths in self.assets.items():
            target = self.noise_dic if kind=="noise" else self.rir_dic
            target[name] = [dict(uid=f"{name}_{i}", path=p) for i,p in
                            enumerate(rng.choices(paths,k=self.num_per_epoch))]

    def _read_speech(self, path):
        return super()._read_speech(archive_stream(path) if "::" in path else path)
