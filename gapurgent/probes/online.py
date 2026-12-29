"""Regenerate the fixed GAP training view for whole-utterance batches."""
import math
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from .cache import digest
from .features import batch_features, load_encoder
from .gap import GapView
from .protocol import SNR, SEED


def audio_samples(path):
    """Match the 16 kHz length after librosa resampling in read_audio."""
    info = sf.info(str(path))
    return math.ceil(info.frames * (16000 / info.samplerate))


class TrainingViews(Dataset):
    def __init__(self, rows, snr, seed):
        self.rows = rows
        self.gap = GapView("train", snr, seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, uid, samples = self.rows[i]
        wave, _, meta = self.gap.render(path, uid, 0)
        if len(wave) != samples or meta["length"] != samples:
            raise ValueError(f"{uid}: expected {samples} samples, got {len(wave)}")
        return i, wave, meta


def _collate(batch):
    ids, waves, metas = zip(*batch)
    return list(ids), list(waves), list(metas)


def _loader(rows, batches, workers, snr, seed):
    return DataLoader(TrainingViews(rows, snr, seed), batch_sampler=batches,
                      collate_fn=_collate, num_workers=workers)


def online_batches(rows, budget, rng, steps, workers):
    lengths = [n for _, _, n in rows]
    return _loader(rows, budget.iter_batches(lengths, rng, steps), workers, SNR, SEED)


class AcousticViews:
    """Map clean target shards once and regenerate the aligned training input."""

    def __init__(self, cache, device):
        self.index = cache.index
        sig = cache.signature
        encoder = Path(self.index["encoder"])
        if sig["layer"] != "weighted" or sig["plc"] or digest(encoder) != sig["encoder_sha256"]:
            raise ValueError("Invalid online acoustic encoder or changed checkpoint")
        self.model = load_encoder(encoder, "weighted", device)
        self.rows, self.spans, self.shards = [], [], []
        for part in cache.parts():
            self.shards.append(range(len(self.rows), len(self.rows) + len(part["segments"])))
            start = 0
            for (uid, _, n), (path, seed), samples in zip(
                    part["segments"], part["sources"], part["samples"], strict=True):
                self.rows.append((Path(path), uid, samples))
                self.spans.append((part, slice(start, start + n), seed))
                start += n
            if any(len(part[k]) != start for k in ("f0", "mel") if k in part):
                raise ValueError("Acoustic labels do not match segment lengths")
        if len(self.rows) != self.index["count"]:
            raise ValueError("Missing acoustic training labels")

    def _order(self, budget, rng):
        # Use exactly the offline shard permutation and bounded sorting windows.
        shards = self.shards.copy()
        rng.shuffle(shards)
        size = budget.buffer_shards
        for start in range(0, len(shards), size):
            window = [i for shard in shards[start:start + size] for i in shard]
            for batch in budget.batches([self.rows[i][2] for i in window], rng):
                yield [window[i] for i in batch]

    def batches(self, budget, rng, workers):
        loader = _loader(self.rows, self._order(budget, rng), workers,
                         self.index["snr"], self.index["seed"])
        for ids, waves, metas in loader:
            selected = [self.spans[i] for i in ids]
            if any(meta["seed"] != seed for meta, (_, _, seed) in zip(metas, selected)):
                raise ValueError("GAP degradation changed since target preparation")
            data = {k: torch.cat([part[k][sl] for part, sl, _ in selected])
                    for k in ("f0", "mel") if k in selected[0][0]}
            states = batch_features(self.model, waves)
            # WavLM can pad one final partial frame. Only score complete windows.
            data["z"] = torch.cat([z[:sl.stop - sl.start]
                                   for z, (_, sl, _) in zip(states, selected)])
            if any(len(y) != len(data["z"]) for y in data.values()):
                raise ValueError("Online states and labels are not aligned")
            yield data, [self.rows[i][1] for i in ids], sum(map(len, waves))
