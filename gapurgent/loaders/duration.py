"""Whole-utterance batches with a budget on unpadded audio samples."""
from dataclasses import dataclass
import math
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "configs/d14_urgent_utterance.yaml"


@dataclass(frozen=True)
class DurationBudget:
    max_seconds: float
    bucket_seconds: float
    buffer_shards: int

    @classmethod
    def load(cls, path=DEFAULT, seconds=None):
        cfg = yaml.safe_load(Path(path).read_text())
        params = cfg["batching"]
        if cfg["pipeline"] != "urgent" or cfg["wav_len"] != 0 or params.pop("mode") != "duration":
            raise ValueError("Expected full-utterance URGENT duration configuration")
        if seconds is not None:
            params["max_seconds"] = seconds
        return cls(**params)

    def __post_init__(self):
        for value in (self.max_seconds, self.bucket_seconds):
            if not math.isfinite(value) or value * 16000 < 1:
                raise ValueError("Duration must be finite and positive")
        if not isinstance(self.buffer_shards, int) or self.buffer_shards < 1:
            raise ValueError("Invalid shard buffer")

    def batches(self, samples, rng, rate=16000):
        """Shuffle within duration bins and shuffle finished batches each pass.

        Carry capacity into the adjacent bin. Oversized utterances stand alone.
        No repeated, dropped or split items, including the final partial batch.
        """
        cap = int(self.max_seconds * rate)
        width = max(1, int(self.bucket_seconds * rate))
        if any(n <= 0 for n in samples):
            raise ValueError("Empty utterance")
        ids = list(range(len(samples)))
        rng.shuffle(ids)
        ids.sort(key=lambda i: samples[i] // width)
        plan, batch, used = [], [], 0
        for i in ids:
            if batch and used + samples[i] > cap:
                plan.append(batch)
                batch, used = [], 0
            batch.append(i)
            used += samples[i]
        if batch:
            plan.append(batch)
        rng.shuffle(plan)
        return plan

    def iter_batches(self, samples, rng, steps):
        if not samples or steps <= 0:
            raise ValueError("Expected nonempty lengths and positive step count")
        while steps:
            for batch in self.batches(samples, rng):
                yield batch
                steps -= 1
                if not steps:
                    return

    def plan(self, samples, rng, steps):
        return list(self.iter_batches(samples, rng, steps))
