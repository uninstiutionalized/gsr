"""GAP simulator regression tests without model weights or private corpora."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from probes.gap import GapView


class GapTest(unittest.TestCase):
    def test_replay_and_full_utterance(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "speech.wav")
            noise = str(Path(d) / "noise.wav")
            sf.write(path, np.sin(np.arange(20000) / 20) * .2, 16000)
            sf.write(noise, np.random.default_rng(0).normal(0, .1, 25000), 16000)
            sim = GapView("train", (-9, -2))
            sim.noise_dic = {"mock": [dict(uid="n", path=noise)]}
            sim.config.prob_reverberation = 1.0  # GAP samples dry when u < threshold
            sim.config.num_augmentations = [0., 0., 1.]
            sim.augmentations = ["clipping", "packet_loss"]
            sim.weight_augmentations = [.5, .5]
            state = random.getstate()
            numpy_state = np.random.get_state()
            x, ref, meta = sim.render(path, "speech", 0)
            self.assertEqual(random.getstate(), state)
            np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
            same, _, replay = sim.render(path, "speech", 0)
            other, _, second = sim.render(path, "speech", 1)
            self.assertTrue(torch.equal(x, same))
            self.assertEqual(meta, replay)
            self.assertFalse(torch.equal(x, other))
            self.assertNotEqual(meta["seed"], second["seed"])
            self.assertEqual(set(meta["effects"]), {"clipping", "packet_loss"})
            self.assertEqual(x.shape, ref.shape)
            self.assertEqual(len(x), 20000)
            self.assertTrue(-9 <= meta["snr"] <= -2)

    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            GapView("train", (5, 5))
