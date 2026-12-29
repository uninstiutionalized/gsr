"""Exercise all understanding heads and read their actual TensorBoard events."""
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import soundfile as sf
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from loaders.duration import DurationBudget
from probes import online, records, understanding as probes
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
                               layer=layer, seed=34, snr=[-5, 15], workers=None)
        shape = (2, 4) if weighted else (4,)
        if task == "pr":
            data = [(torch.ones(n, *shape), [1, 2]) for n in (4, 6)]
        else:
            data = [(torch.ones(*shape), 0), (-torch.ones(*shape), 1)]
        labels = ["blank", "a", "b"]
        spec = dict(train=2, test=2, steps=20)
        rows = [(probes.ROOT / f"{i}.wav", y) for i, (_, y) in enumerate(data)]
        waves = [torch.ones(1280), torch.ones(1920)]
        metas = [dict(length=len(w), view=0) for w in waves]
        batches = [([0, 1], waves, metas)] * spec["steps"]
        with patch.dict(probes.TASKS, {task: spec}), \
                patch.object(probes, "records", return_value=(labels, [rows, rows])), \
                patch.object(probes, "encode", return_value=(data, [1280, 1920])) as encode, \
                patch.object(probes, "audio_samples", side_effect=[1280, 1920]), \
                patch.object(probes, "online_batches", return_value=batches) as online, \
                patch.object(probes, "batch_features", return_value=[z for z, _ in data]) as extract:
            probes.run(model, task, args)
        self.assertCountEqual([c.args[3] for c in encode.call_args_list],
                              ["test_assets"] if weighted else ["train", "test_assets"])
        out = root / task
        if weighted:
            self.assertEqual(online.call_args.args[-1], 4)
            self.assertEqual(extract.call_count, 20)
            self.assertEqual(extract.call_args.kwargs["pool"], task != "pr")
            entries = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            self.assertEqual([(r["row"], r["uid"], r["view"]) for r in entries],
                             [(0, "0.wav", 0), (1, "1.wav", 0)])
        else:
            online.assert_not_called()
            extract.assert_not_called()
        events = EventAccumulator(str(out / "tensorboard"), size_guidance={"scalars": 0}).Reload()
        metric = "test/per" if task == "pr" else "test/accuracy"
        for tag in ("train/loss", "test/loss", metric):
            points = events.Scalars(tag)
            interval = 1 if tag == "train/loss" else 2
            self.assertEqual([p.step for p in points], list(range(interval, 21, interval)), tag)
            self.assertTrue(all(math.isfinite(p.value) for p in points), tag)
        report = json.loads((out / "results.json").read_text())
        self.assertEqual(report["train_extraction"], "online" if weighted else "offline")
        self.assertEqual(report["selection"], "last")
        self.assertEqual(report["steps"], 20)
        self.assertAlmostEqual(events.Scalars(metric)[-1].value, report["test"][metric.split("/")[1]])


class OnlineBatches(unittest.TestCase):
    def test_repeated_whole_utterances(self):
        budget = DurationBudget(max_seconds=1, bucket_seconds=.25, buffer_shards=1)
        lengths = [4001, 6001, 20001]
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i, n in enumerate(lengths):
                path = Path(tmp) / f"{i}.wav"
                sf.write(path, torch.zeros(2*n - 1).numpy(), 32000)
                rows.append((path, f"clip{i}", online.audio_samples(path)))
            self.assertEqual([r[2] for r in rows], lengths)

            def render(path, uid, view):
                i = int(path.stem)
                wave = torch.full((lengths[i],), float(i))
                return wave, None, dict(uid=uid, view=view, length=len(wave))

            with patch.object(online.GapView, "render", side_effect=render):
                batches = list(online.online_batches(rows, budget, random.Random(34), 6, workers=0))
            expected = list(budget.iter_batches(lengths, random.Random(34), 6))
            self.assertEqual([ids for ids, _, _ in batches], expected)
            for ids, waves, metas in batches:
                self.assertTrue(sum(map(len, waves)) <= 16000 or len(ids) == 1)
                for i, wave, meta in zip(ids, waves, metas, strict=True):
                    self.assertEqual(meta, dict(uid=f"clip{i}", view=0, length=lengths[i]))
                    torch.testing.assert_close(wave, torch.full((lengths[i],), float(i)))

    def test_length_mismatch(self):
        for frames, recorded in [(99, 100), (100, 99)]:
            result = torch.zeros(frames), None, {"length": recorded}
            with patch.object(online.GapView, "render", return_value=result):
                views = online.TrainingViews([(Path("x.wav"), "clip", 100)], [-5, 15], 34)
                with self.assertRaisesRegex(ValueError, "clip: expected 100"):
                    views[0]
