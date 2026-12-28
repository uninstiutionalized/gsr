import random
import tempfile
import unittest
from pathlib import Path

import torch
from loaders.duration import DurationBudget
from probes.acoustic import utterance_batches
from probes.frozen_test import index


class DurationTests(unittest.TestCase):
    def test_test_set_schedule(self):
        from probes.protocol import TASKS, evaluation_steps
        for task in ("acoustic", "pr", "sid", "er"):
            interval = 5000 if task == "er" else 50000
            self.assertEqual(evaluation_steps(task, TASKS[task]["steps"]),
                             {i * interval for i in range(1, 11)})
            self.assertEqual(evaluation_steps(task, 2), {2})

    def test_probe_budget_boundaries(self):
        budget = DurationBudget.load()
        self.assertEqual((budget.max_seconds, budget.bucket_seconds), (90, 2))
        cap = 90 * 16000
        lengths = [40 * 16000, 50 * 16000, cap + 1]
        batches = budget.batches(lengths, random.Random(34))
        self.assertCountEqual(batches, [[0, 1], [2]])
        lengths[1] += 1
        self.assertCountEqual(budget.batches(lengths, random.Random(34)), [[0], [1], [2]])

    def test_duration_bounds_and_replay(self):
        budget = DurationBudget.load(seconds=10)
        lengths = [16000 * d for d in [4, 1, 10, 3, 27, 3, 5, 2, 1, 1, 3]]
        batches = budget.batches(lengths, random.Random(34))
        self.assertEqual(batches, budget.batches(lengths, random.Random(34)))
        self.assertEqual(sorted(i for b in batches for i in b), list(range(len(lengths))))
        self.assertIn([4], batches)
        self.assertTrue(any(len(b) > 1 for b in batches))
        for b in batches:
            self.assertTrue(sum(lengths[i] for i in b) <= 160000 or len(b) == 1)
        with self.assertRaises(ValueError):
            DurationBudget.load(seconds=0)

    def test_fixed_steps_repeat_cached_ids(self):
        budget = DurationBudget.load(seconds=7)
        lengths = [16000 * i for i in (2, 5, 12, 1)]
        plan = list(budget.iter_batches(lengths, random.Random(34), 25))
        self.assertEqual(len(plan), 25)
        self.assertEqual(plan, list(budget.iter_batches(lengths, random.Random(34), 25)))
        self.assertEqual({i for b in plan for i in b}, set(range(4)))
        self.assertTrue(all(len(b) == 1 or sum(lengths[i] for i in b) <= 112000 for b in plan))

    def test_audio_boundaries(self):
        # Variable-length features from two shards, including an over-budget clip.
        def shard(ids):
            z = torch.cat([torch.full((i * 50, 1), float(i)) for i in ids])
            return dict(segments=[(str(i), "gap", i*50) for i in ids],
                        samples=[i * 16000 for i in ids], z=z, mel=2*z)
        found = []
        for batch, ids, samples in utterance_batches(
                [shard([2, 5]), shard([3, 18])], DurationBudget.load(seconds=10), random.Random(9)):
            found.extend(ids)
            self.assertEqual(samples, sum(map(int, ids)) * 16000)
            torch.testing.assert_close(batch["z"], shard(list(map(int, ids)))["z"])
            torch.testing.assert_close(batch["mel"], batch["z"] * 2)
        self.assertEqual(sorted(map(int, found)), [2, 3, 5, 18])

    def test_test_cache_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.jsonl").write_text('{"uid":"u","length":4,"offset":0}\n')
            (root / "audio.f32").write_bytes(b"")
            with self.assertRaises(ValueError):
                index(root)
