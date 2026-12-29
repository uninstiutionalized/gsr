"""No downloads or accelerators needed for the paired StuPASE protocol."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from stu_eval.__main__ import candidates, main
from stu_eval.assets import check
from stu_eval.backend import Backend, seed_for
from stu_eval.metrics import compare, DNSMOS


class TestStuPASE(unittest.TestCase):
    def test_paired_flow_and_scale(self):
        engine = Backend.__new__(Backend)
        engine.device = torch.device("cpu")
        engine.model = Mock(side_effect=lambda x, **kwargs: torch.randn_like(x))
        x = torch.linspace(-.1, .4, 4000)
        state = torch.random.get_rng_state()
        y = engine.enhance(x, seed_for("utterance", 34))
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        torch.testing.assert_close(y.abs().max(), x.abs().max())
        torch.testing.assert_close(y, engine.enhance(x, seed_for("utterance", 34)))
        self.assertFalse(torch.equal(y, engine.enhance(x, seed_for("other", 34))))
        self.assertEqual(engine.model.call_args.kwargs,
                         dict(steps=8, cfg_strength=.5, sway_sampling_coef=-1.))
        for n in (640, 1920000):
            with self.assertRaises(ValueError):
                engine.enhance(torch.ones(n), 34)

    def test_missing_or_invalid_checkpoint_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "model.pt"
            with self.assertRaises(FileNotFoundError):
                candidates([("v1", p)])
            p.write_bytes(b"not a release")
            with self.assertRaises(ValueError):
                check(p, "0"*64)
            for name in ("..", "noisy", "dewavlm_r", "a/b", "v1"):
                with self.assertRaises(ValueError):
                    candidates([("v1", p), (name, p)])

    def test_comparison_requires_identical_audio_and_seed(self):
        row = dict(uid="first", seed=13, language="eng", mel_mae=2.,
                   input_sha256="x", reference_sha256="y", wer_units=3, wer_edits=0)
        for k in ("uid", "seed", "input_sha256", "reference_sha256", "wer_units"):
            with self.assertRaises(ValueError):
                compare({"dewavlm_r": [row], "v": [dict(row, **{k: None})]})
        scores = compare({"dewavlm_r": [row], "v": [dict(row, mel_mae=1., wer_edits=1)]})
        self.assertEqual(scores["delta_vs_dewavlm_r"]["v"]["mel_mae"], -1.)
        self.assertAlmostEqual(scores["delta_vs_dewavlm_r"]["v"]["wer_pct"], 100 / 3)

    def test_dns_windows(self):
        dns = DNSMOS.__new__(DNSMOS)
        dns.session = Mock()
        dns.session.run.return_value = [np.array([[2., 3., 4.]])]
        result = dns.score(torch.ones(24000))
        self.assertAlmostEqual(result["dnsmos_ovrl"], -.06766283 * 16 + 1.11546468 * 4 + .04602535)
        for call in dns.session.run.call_args_list:
            self.assertEqual(call.args[1]["input_1"].shape, (1, 144160))

    def test_urgent_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scp = folder / "data/non_blind"
            scp.mkdir(parents=True)
            out = folder / "out"
            for name in ("DeWavLM-R.pt", "v1.pt", "v2.pt"):
                (folder / name).write_text(name)
            for name, value in (("text", "a yes\nb hello\n"), ("utt2lang", "a eng\nb zho\n"),
                                ("wav.scp", "a a.wav\nb b.wav\n"),
                                ("spk1.scp", "a a-ref.wav\nb b-ref.wav\n")):
                (scp / name).write_text(value)
            for uid, sr in (("a", 8000), ("b", 48000)):
                clean = .2 * np.sin(np.arange(sr) * (2 * np.pi * 200 / sr))
                sf.write(folder / f"{uid}.wav", clean / 2, sr)
                sf.write(folder / f"{uid}-ref.wav", clean, sr)
            with patch.dict("stu_eval.__main__.TASKS", acoustic={"test": 2}), \
                    patch("stu_eval.__main__.Backend") as create:
                model = create.return_value
                model.enhance.side_effect = lambda x, seed: x * 2
                main(["--out", str(out), "--test-root", str(folder), "--weights", str(folder),
                      "--encoder", "v1", str(folder / "v1.pt"),
                      "--encoder", "v2", str(folder / "v2.pt"), "--smoke"])
                self.assertEqual(create.call_count, 1)
                self.assertEqual(model.replace_encoder.call_count, 2)
                self.assertEqual(model.enhance.call_count, 6)
            result = json.loads((out / "results.json").read_text())
            self.assertIn("Mel MAE", (out / "results.md").read_text(encoding="utf-8"))
            self.assertEqual(result["count"], 2)
            self.assertEqual(set(result["by_language"]), {"eng", "zho"})
            self.assertEqual(result["delta_vs_dewavlm_r"]["v1"], {"mel_mae": 0.})
            for name in ("dewavlm_r", "v1", "v2"):
                self.assertEqual(sf.info(out / name / "00000.wav").samplerate, 16000)
                self.assertEqual(sf.info(out / name / "00001.wav").frames, 16000)
