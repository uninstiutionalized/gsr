"""Synthetic supervision only. No corpus, tokenizer or checkpoint needed."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from models.auxiliary import PredictionHeads
from models.auxiliary.tasks import SupervisedHeads
from train.train_dewavlm import Trainer


TASKS = {"asr": {"weight": 0.1, "vocab_size": 8},
         "er": {"weight": 0.2, "num_classes": 5}}


class TestTasks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(34)
        self.z = torch.randn(2, 8, 16, requires_grad=True)
        self.info = {"asr_tokens": [[2, 2, 1], [0, 0, 0]],
                     "asr_lengths": [3, 0], "emotion_id": [-100, 4],
                     "feature_lengths": [6, 5]}
        self.tasks = SupervisedHeads(16, TASKS)

    def test_partial_labels_and_padding(self):
        terms = self.tasks(self.z, self.info)
        for name, row, length in [("asr", 0, 6), ("er", 1, 5)]:
            self.assertEqual(terms[name + "_count"].item(), 1)
            grad, = torch.autograd.grad(terms[name], self.z, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and grad[row].norm() > 0)
            self.assertEqual(grad[1-row].abs().sum(), 0.)
            self.assertEqual(grad[row, length:].abs().sum(), 0.)

    def test_no_labels(self):
        for info in ({}, {"emotion_id": [-100, -100]},
                     {"asr_tokens": [[0], [0]], "asr_lengths": [0, 0]}):
            for term in self.tasks(self.z, info).values():
                self.assertEqual(term.item(), 0.)
                self.assertFalse(term.requires_grad)

    def test_alignment_errors(self):
        for change in ({"feature_lengths": [3, 5]}, {"asr_lengths": [4, 0]},
                       {"asr_tokens": [[2, 0, 1], [0, 0, 0]]}):
            with self.assertRaises(ValueError):
                self.tasks(self.z, {**self.info, **change})

    def test_trainer(self):
        class Teacher(nn.Module):
            weights = {"speaker": .1}
            dims = {"speaker": 8}

            def forward(self, clean):
                return torch.zeros_like(clean), {"speaker": torch.ones(len(clean), 8)}

        t = Trainer.__new__(Trainer)
        t.teacher = Teacher()
        t.heads = PredictionHeads(16, t.teacher, TASKS)
        t.loss_func, t.gan, t.world_size = nn.MSELoss(), None, 1
        no_labels, _ = t._objective(self.z, self.z)
        loss, terms = t._objective(self.z, self.z, info=self.info)
        torch.testing.assert_close(loss, no_labels + .1 * terms["asr"] + .2 * terms["er"])
        self.assertNotIn("layer23", terms)
        loss.backward()
        for name in TASKS:
            self.assertGreater(t.heads.tasks.heads[name].proj[-1].weight.grad.norm(), 0.)
        clone = PredictionHeads(16, t.teacher, TASKS)
        clone.load_state_dict(t.heads.state_dict(), strict=True)
        for task in TASKS:
            torch.testing.assert_close(clone.tasks(self.z, self.info)[task], terms[task])

    def test_generator_presets(self):
        from models.auxiliary.holitok import HoliTokWaveDecoder
        with torch.device("meta"):
            # No allocation for the large decoder in CPU tests.
            large = HoliTokWaveDecoder(1024, 1536)
            old = HoliTokWaveDecoder(1024, 512)
        self.assertEqual(large.channels, (1536, 768, 384, 192, 96, 48, 24))
        self.assertEqual(sum(p.numel() for p in large.parameters()), 127824120)
        self.assertEqual(sum(p.numel() for p in old.parameters()), 16311976)


if __name__ == "__main__":
    unittest.main()
