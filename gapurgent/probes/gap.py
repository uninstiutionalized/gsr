"""Use the GAP-URGENT simulator with task-specific speech and split-specific assets."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from loaders.dataloader import URGENT3Dataset
from loaders.holdout import is_reserved

SPLITS = ("train", "validation", "test_assets")


@lru_cache(maxsize=3)
def assets(split):
    if split not in SPLITS:
        raise ValueError(split)
    pools = {"noise": defaultdict(list), "rir": defaultdict(list)}
    with open(f"../data/{split}.tsv") as f:
        for line in f:
            if line.startswith("speech\t"):
                continue
            kind, source, path = line.rstrip("\n").split("\t", 2)
            if is_reserved(kind, source, path) != (split == "test_assets"):
                raise ValueError(f"Wrong split for {path}")
            group = pools[kind][source]
            group.append(dict(uid=f"{source}_{len(group)}", path=path))
    if not all(pools.values()):
        raise ValueError(f"Missing noise or RIR in {split}")
    return pools


class GapView(URGENT3Dataset):
    def __init__(self, split, snr=(-5, 15), seed=34):
        if snr[0] >= snr[1]:
            raise ValueError("Expected increasing SNR bounds")
        self.split, self.seed, self.snr_range = split, seed, snr
        self.default_fs, self.wav_len, self.random_start = 16000, 0, False
        mode = "train" if split == "train" else "validation"
        self.config = OmegaConf.load(f"configs/d14_sim_{mode}.yaml")
        self.augmentations = list(self.config.augmentations)
        weights = np.array([v.weight for v in self.config.augmentations.values()])
        self.weight_augmentations = weights / weights.sum()
        # Lazily load in each extraction worker, never pickle full manifests.
        self.noise_dic = None

    def render(self, path, uid, view):
        if self.noise_dic is None:
            pools = assets(self.split)
            self.noise_dic, self.rir_dic = pools["noise"], pools["rir"]
        key = f"{self.seed}:{self.split}:{uid}:{view}".encode()
        state, np_state = random.getstate(), np.random.get_state()
        try:
            # A codec or severe clipping can silence a view. Keep the original
            # recording and label; resample only the degradation deterministically.
            for attempt in range(5):
                token = key if not attempt else key + f":retry{attempt}".encode()
                seed = int.from_bytes(hashlib.blake2s(token, digest_size=8).digest(), "little")
                random.seed(seed)
                np.random.seed(seed % 2**32)
                noisy, target, meta = self.simulate(
                    dict(id=uid, uid=uid, path=str(path)), seed, trace=True)
                if np.isfinite(noisy).all() and np.any(noisy):
                    meta["retries"] = attempt
                    break
            else:
                raise ValueError(f"Invalid GAP simulation for {uid} view {view}")
        finally:
            random.setstate(state)
            np.random.set_state(np_state)
        meta["view"] = view
        return torch.from_numpy(noisy[0]), torch.from_numpy(target[0]), meta
