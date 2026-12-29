"""CPU regression tests with a tiny WavLM and synthetic speech-like test tones."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from models.wavlm.WavLM import WavLM, WavLMConfig
from probes.acoustic import evaluate, add_metrics, loss, main, summarize
from probes.cache import Cache
from probes.pairs import Pairs, log_mel, pitch, read_pairs


class TestAcousticProbes(unittest.TestCase):
    def test_alignment(self):
        x = torch.sin(torch.arange(16080) * (2 * torch.pi * 220 / 16000))
        f0 = pitch(x)
        self.assertEqual(f0.shape, (50, 3))
        self.assertEqual(log_mel(x).shape, (50, 80))
        self.assertGreater(int(f0[:, 1].sum()), 40)
        self.assertAlmostEqual(float(200 * 2**f0[:, 0].median()), 220, delta=4)

    def test_voicing(self):
        from collections import defaultdict
        pred = torch.tensor([[1., -1.], [4., -1.]], requires_grad=True)
        target = torch.tensor([[0., 1., .9], [0., 0., 0.]])
        sums = defaultdict(int)
        add_metrics(sums, {"f0": pred}, {"z": pred, "f0": target})
        stats = summarize(sums)
        self.assertEqual(stats["vuv_error_pct"], 50)
        self.assertEqual(stats["f0_mae_cents"], 1200)
        loss("f0", pred, torch.zeros_like(target)).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[:, 0] == 0).all())

    def test_pair_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "wav.scp").write_text("a x.wav\nb z.wav\n")
            (p / "spk1.scp").write_text("a y.wav\n")
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                read_pairs(p)
            (p / "spk1.scp").write_text("b w.wav\na y.wav\n")
            pairs = read_pairs(p)
            self.assertEqual(pairs[0][2], p.resolve() / "y.wav")
            sf.write(p / "x.wav", np.ones(450), 16000)
            sf.write(p / "y.wav", np.ones(800), 16000)
            with self.assertRaisesRegex(ValueError, "unaligned"):
                Pairs(pairs, "mel")[0]
            self.assertIsNone(Pairs(pairs, "mel", skip_invalid=True)[0][2])

    def test_real_encoder_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg = WavLMConfig(dict(encoder_layers=2, encoder_embed_dim=16, conv_pos=8,
                conv_pos_groups=2, encoder_attention_heads=2, encoder_ffn_embed_dim=32,
                conv_feature_layers="[(8,10,5)] + [(8,3,2)] * 4 + [(8,2,2)] * 2"))
            model = WavLM(cfg)
            ckpt = p / "tiny.pt"
            torch.save({"cfg": vars(cfg), "model": model.state_dict()}, ckpt)
            rng = np.random.default_rng(12)
            for i, split in enumerate(["train", "dev", "test"]):
                audio = .2 * np.sin(np.arange(16534) * 2 * np.pi * (200+i*20) / 32000)
                sf.write(p / f"{split}-n.wav", audio + rng.normal(0, .02, len(audio)), 32000)
                sf.write(p / f"{split}-c.wav", audio, 32000)
                manifest = p / f"{split}.tsv"
                manifest.write_text("id\tnoisy\tclean\tcondition\n"
                                    f"u\t{split}-n.wav\t{split}-c.wav\tnoise\n")
                main(["extract", "--layer", "2", "--plc", "--encoder", str(ckpt),
                      "--device", "cpu", "--pairs", str(manifest), "--out", str(p / split)])
            data = Cache(p / "train")
            self.assertEqual(next(data.parts())["z"].shape, (25, 16))
            with self.assertRaisesRegex(ValueError, "shared"):
                data.check(data.signature, "both", data.paths)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                data.check(dict(data.signature, layer=1), "mel", set())
            from unittest.mock import patch
            spec = dict(train=1, test=1, steps=5)
            with patch.dict("probes.protocol.TASKS", acoustic=spec), patch(
                    "probes.acoustic.evaluate", wraps=evaluate) as check:
                main(["train", "--device", "cpu", "--train", str(p / "train"),
                      "--monitor-test", str(p / "test"), "--fixed-budget", "--out", str(p / "timed")])
            timed = json.loads((p / "timed/run.json").read_text())
            self.assertEqual(timed["steps"], 5)
            self.assertAlmostEqual(timed["hours_seen"] * 3600, 5 * 8267 / 16000)
            self.assertEqual(check.call_count, 5)
            events = EventAccumulator(str(p / "timed/tensorboard")).Reload()
            for prefix in ("train", "test"):
                for name in ("loss", "mel_loss", "f0_loss"):
                    self.assertEqual([e.step for e in events.Scalars(f"{prefix}/{name}")],
                                     [1, 2, 3, 4, 5])
            self.assertEqual([c.kwargs["breakdown"] for c in check.call_args_list],
                             [False] * 4 + [True])
            self.assertTrue((p / "timed/results.json").exists())
            monitored = p / "monitor"
            main(["train", "--device", "cpu", "--train", str(p / "train"),
                  "--monitor-test", str(p / "test"), "--epochs", "2", "--out", str(monitored)])
            self.assertFalse((monitored / "best.json").exists())
            self.assertTrue((monitored / "last_f0.pt").exists())
            final = json.loads((monitored / "results.json").read_text())
            main(["test", "--device", "cpu", "--run", str(monitored), "--data", str(p / "test"),
                  "--output", str(monitored / "results.json")])
            self.assertEqual(json.loads((monitored / "results.json").read_text())["selection"], "last")
            self.assertEqual(final, json.loads((monitored / "results.json").read_text()))
            for task in ("both", "mel", "f0"):
                run = p / task
                main(["train", "--task", task, "--device", "cpu", "--train", str(p / "train"),
                      "--dev", str(p / "dev"), "--epochs", "2", "--out", str(run)])
                main(["test", "--device", "cpu", "--run", str(run), "--data", str(p / "test"),
                      "--output", str(run / "test.json")])
                scores = json.loads((run / "test.json").read_text())
                self.assertEqual(scores["overall"], scores["by_condition"]["noise"])
                self.assertEqual("mel_mae" in scores["overall"], task != "f0")
                self.assertEqual("f0_mae_cents" in scores["overall"], task != "mel")
