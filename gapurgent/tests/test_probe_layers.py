"""CPU regression for single-layer and learned layer-mixture probes."""
import argparse
import json
import os
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from models.wavlm.WavLM import WavLM, WavLMConfig
from probes.acoustic import main
from probes.cache import Cache
from probes.features import add_layer_option, features, load_encoder, make_head
from probes.understanding import FrameStore


class ProbeLayers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = WavLMConfig(dict(
            encoder_layers=2, encoder_embed_dim=16, conv_pos=8, conv_pos_groups=2,
            encoder_attention_heads=2, encoder_ffn_embed_dim=32,
            conv_feature_layers="[(8,10,5)] + [(8,3,2)] * 4 + [(8,2,2)] * 2",
        ))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            torch.save({"cfg": vars(cfg), "model": WavLM(cfg).state_dict()}, self.root / "tiny.pt")
        for split, hz in [("train", 200), ("test", 240)]:
            audio = .2 * np.sin(np.arange(8080) * 2 * np.pi * hz / 16000)
            sf.write(self.root / f"{split}.wav", audio, 16000)
            noise = np.random.default_rng(13).normal(0, .02, len(audio))
            sf.write(self.root / f"{split}-n.wav", audio + noise, 16000)
            (self.root / f"{split}.tsv").write_text(
                f"id\tnoisy\tclean\n{split}\t{split}-n.wav\t{split}.wav\n")

    def extract(self, layer, split="train"):
        out = self.root / f"{split}-{layer}"
        main(["extract", "--layer", str(layer), "--encoder", str(self.root / "tiny.pt"),
              "--device", "cpu", "--pairs", str(self.root / f"{split}.tsv"), "--out", str(out)])
        return Cache(out)

    def test_layer_order_and_bounds(self):
        with self.assertRaises(ValueError):
            self.extract(3)
        mixed = self.extract("weighted")
        self.assertEqual(mixed.signature["layer"], "weighted")
        features = next(mixed.parts())["z"]
        self.assertEqual(features.shape, (25, 3, 16))
        for layer in range(3):
            single = self.extract(layer)
            torch.testing.assert_close(features[:, layer], next(single.parts())["z"])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                mixed.check(single.signature, "both", set())

    def test_learned_weights_survive_reload(self):
        train, test = self.extract("weighted"), self.extract("weighted", "test")
        run = self.root / "run"
        main(["train", "--train", str(train.root), "--monitor-test", str(test.root),
              "--device", "cpu", "--max-steps", "5", "--out", str(run)])
        result = json.loads((run / "results.json").read_text())
        weights = result["layer_weights"]
        self.assertEqual(set(weights), {"f0", "mel"})
        for values in weights.values():
            self.assertEqual(len(values), 3)
            self.assertTrue(all(v >= 0 for v in values))
            self.assertAlmostEqual(sum(values), 1.0, places=6)
            self.assertGreater(max(values) - min(values), 1e-6)
        self.assertNotEqual(weights["f0"], weights["mel"])
        report = self.root / "reloaded.json"
        main(["test", "--device", "cpu", "--run", str(run), "--data", str(test.root),
              "--output", str(report)])
        reloaded = json.loads(report.read_text())
        self.assertEqual(reloaded["layer_weights"], weights)
        self.assertEqual(reloaded["overall"], result["overall"])

    def test_raw_states_and_legacy_model_default(self):
        model = load_encoder(self.root / "tiny.pt", "weighted", "cpu")
        x = torch.randn(8080)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        raw = model.wavlm.extract_features(x[None], output_layer=2, mask=False)[0]["layer_reps"]
        stacked = torch.stack([z[0] for z in raw], dim=1)
        torch.testing.assert_close(features(model, x), stacked)
        torch.testing.assert_close(features(model, x, pool=True), stacked.mean(0))
        normal = model(x[None], mask=False)
        for before, after in zip(raw, normal):
            expected = torch.nn.functional.layer_norm(before, before.shape[1:], eps=1e-6)
            torch.testing.assert_close(after, expected)
        cache = self.extract(2)
        self.assertEqual(cache.signature["feature_norm"], "none")
        legacy = dict(cache.signature)
        del legacy["feature_norm"]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cache.check(legacy, "both", set())

    def test_scalar_mixture_and_disk_frames(self):
        spec = dict(layer="weighted", layers=[0, 1, 2], dim=16)
        head = make_head(spec, 4)
        z = torch.randn(21, 3, 16)
        torch.testing.assert_close(head(z), head.linear(z.mean(1)))
        with torch.no_grad():
            head.logits.copy_(torch.tensor([-1., 0., 1.]))
        target = (z * head.logits.softmax(0)[None, :, None]).sum(1)
        torch.testing.assert_close(head(z), head.linear(target))
        torch.testing.assert_close(head(z.mean(0, keepdim=True)), head(z).mean(0, keepdim=True))
        frames = FrameStore(self.root)
        self.addCleanup(frames.close)
        frames.append((z[:6].half(), [1]))
        frames.append((z[6:].half(), [2, 3]))
        self.assertEqual(frames[1][1], [2, 3])
        torch.testing.assert_close(frames[1][0], z[6:].half())
        torch.testing.assert_close(frames[0][0], z[:6].half())
        self.assertEqual(len(list(frames)), 2)

    def test_layer_priority(self):
        with patch.dict(os.environ, LAYER="weighted"):
            parser = argparse.ArgumentParser()
            add_layer_option(parser)
            self.assertEqual(parser.parse_args([]).layer, "weighted")
            self.assertEqual(parser.parse_args(["--layer", "0"]).layer, 0)
