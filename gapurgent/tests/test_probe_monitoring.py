"""Exercise all understanding heads and read their actual TensorBoard events."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from probes import records, understanding as probes
from probes.training import validation_steps


class ProbeMonitoring(unittest.TestCase):
    def test_deciles(self):
        for task, spec in probes.TASKS.items():
            interval = 5000 if task == "er" else 50000
            self.assertEqual(validation_steps(spec["steps"]), {interval * i for i in range(1, 11)})
        self.assertEqual(validation_steps(2), {1, 2})
        self.assertEqual(validation_steps(13), {2, 3, 4, 6, 7, 8, 10, 11, 12, 13})

    def test_sid_monitor_uses_split_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subset, ids in (("dev", ["a", "b"]), ("test", ["c"])):
                folder = root / "VoxCeleb1" / subset
                folder.mkdir(parents=True)
                (folder / "wav.scp").write_text("".join(f"spk/{i}.wav\n" for i in ids))
            labels = root / "voxceleb1" / "veri_test_class.txt"
            labels.parent.mkdir()
            labels.write_text("1 spk/a.wav\n2 spk/b.wav\n3 spk/c.wav\n")
            with patch.multiple(records, ROOT=root, DS=root):
                speakers, (train, test) = records.records("sid", smoke=False)
            self.assertEqual(speakers, ["spk"])
            self.assertEqual([(p.name, y) for p, y in train], [("a.wav", 0)])
            self.assertEqual([(p.name, y) for p, y in test], [("c.wav", 0)])

    def test_training_and_evaluation_steps(self):
        for task in ("pr", "sid", "er"):
            for layer in (1, "weighted"):
                with self.subTest(task=task, layer=layer), tempfile.TemporaryDirectory() as tmp:
                    self.check_run(task, layer, Path(tmp))

    def check_run(self, task, layer, root):
        weighted = layer == "weighted"
        model = SimpleNamespace(cfg=SimpleNamespace(encoder_embed_dim=4),
                                output_layer=[0, 1] if weighted else layer)
        args = SimpleNamespace(out=root, device="cpu", encoder="fake.pt", smoke=False,
                               layer=layer, seed=34, snr=[-5, 15])
        shape = (2, 4) if weighted else (4,)
        if task == "pr":
            data = [(torch.ones(n, *shape), [1, 2]) for n in (4, 6)]
        else:
            data = [(torch.ones(*shape), 0), (-torch.ones(*shape), 1)]
        labels = ["blank", "a", "b"]
        spec = dict(train=2, test=2, steps=20)
        with patch.dict(probes.TASKS, {task: spec}), \
                patch.object(probes, "records", return_value=(labels, [data, data])), \
                patch.object(probes, "encode", return_value=(data, [1280, 1920])) as encode:
            probes.run(model, task, args)
        self.assertCountEqual([c.args[3] for c in encode.call_args_list], ["train", "test_assets"])

        out = root / task
        events = EventAccumulator(str(out / "tensorboard"), size_guidance={"scalars": 0}).Reload()
        metric = "test/per" if task == "pr" else "test/accuracy"
        for tag in ("train/loss", "test/loss", metric):
            points = events.Scalars(tag)
            interval = 1 if tag == "train/loss" else 2
            self.assertEqual([p.step for p in points], list(range(interval, 21, interval)), tag)
            self.assertTrue(all(math.isfinite(p.value) for p in points), tag)
        report = json.loads((out / "results.json").read_text())
        self.assertEqual(report["selection"], "last")
        self.assertEqual(report["steps"], 20)
        self.assertAlmostEqual(events.Scalars(metric)[-1].value, report["test"][metric.split("/")[1]])
