"""Shared optimizer, progress accounting and TensorBoard logging for frozen probes."""
from contextlib import contextmanager
import json
import math

import torch
from torch.utils.tensorboard import SummaryWriter


def validation_steps(steps):
    """First completed update at or beyond each decile, including the last."""
    if steps <= 0:
        raise ValueError("Expected a positive step budget")
    return {(steps * k + 9) // 10 for k in range(1, 11)}


class ProbeRun:
    def __init__(self, out, heads, lr, steps):
        self.out = out
        self.heads = heads
        self.optimizer = torch.optim.Adam(
            (p for head in heads.values() for p in head.parameters()), lr=lr)
        self.checks = validation_steps(steps) if steps is not None else set()
        self.step = self.samples = self.examples = 0

    def __enter__(self):
        self.writer = SummaryWriter(log_dir=str(self.out / "tensorboard"), flush_secs=10)
        self.batches = (self.out / "batches.jsonl").open("w")
        return self

    def __exit__(self, *exc):
        self.batches.close()
        self.writer.close()

    @property
    def validation_due(self):
        return self.step in self.checks

    def update(self, losses, samples, **batch):
        total = sum(losses.values())
        value = total.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"{self.out}: non-finite loss at step {self.step + 1}")
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        self.optimizer.step()
        self.step += 1
        self.samples += samples
        self.examples += len(batch["ids"] if "ids" in batch else batch["rows"])
        print(json.dumps(dict(seconds=samples / 16000, **batch)), file=self.batches)
        self.writer.add_scalar("train/loss", value, self.step)
        for name, loss in losses.items():
            if name != "loss":
                self.writer.add_scalar(f"train/{name}", loss.detach(), self.step)

    @contextmanager
    def evaluating(self):
        for head in self.heads.values():
            head.eval()
        try:
            yield
        finally:
            for head in self.heads.values():
                head.train()

    def record(self, metrics, split="test", **extra):
        record = json.dumps(dict(step=self.step, **extra, **metrics), allow_nan=False)
        print(self.out.name, split, record, flush=True)
        path = "test_curve.jsonl" if split == "test" else "dev.jsonl"
        with (self.out / path).open("a") as f:
            print(record, file=f)
        for name, value in metrics.items():
            if value is not None:
                self.writer.add_scalar(f"{split}/{name}", value, self.step)
        self.writer.flush()
        self.batches.flush()
