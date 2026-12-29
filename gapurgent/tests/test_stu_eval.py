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
from stu_eval.assets import check, digest
from stu_eval.backend import Backend, seed_for
from stu_eval.metrics import compare, DNSMOS


class TestStuPASE(unittest.TestCase):
    def test_paired_flow_and_scale(self):
        engine = Backend.__new__(Backend)
        engine.device = torch.device("cpu")
        engine.encoder = Mock(return_value=torch.ones(1, 12, 1024))
        engine.vocoder = Mock()
        engine.cfm = Mock()

        def sample(cond, **kwargs):
            # A full final Mel frame can produce extra waveform samples.
            return torch.randn(1, 1, cond.shape[-1] + 80), None

        engine.cfm.sample.side_effect = sample
        x = torch.linspace(-.1, .4, 4000)
        state = torch.random.get_rng_state()
        y = engine.enhance(x, seed_for("utterance", 34))
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        torch.testing.assert_close(y.abs().max(), x.abs().max())
        torch.testing.assert_close(y, engine.enhance(x, seed_for("utterance", 34)))
        self.assertFalse(torch.equal(y, engine.enhance(x, seed_for("other", 34))))
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(engine.encoder.call_args.kwargs["mask"])
        call = engine.cfm.sample.call_args.kwargs
        self.assertIs(call["text"], engine.encoder.return_value)
        self.assertIs(call["vocoder"], engine.vocoder)
        self.assertTrue(call["no_ref_audio"])
        torch.testing.assert_close(call["cond_noisy"], x[None])
        self.assertEqual((call["steps"], call["cfg_strength"], call["sway_sampling_coef"]),
                         (8, .5, -1.))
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
            for name in ("..", "noisy", "baseline", "a/b", "v1"):
                with self.assertRaises(ValueError):
                    candidates([("v1", p), (name, p)])

    def test_comparison_requires_identical_audio_and_seed(self):
        row = dict(uid="first", seed=13, language="eng", mel_mae=2.,
                   input_sha256="x", reference_sha256="y", wer_units=3, wer_edits=0)
        for k in ("uid", "seed", "input_sha256", "reference_sha256", "wer_units"):
            with self.assertRaises(ValueError):
                compare({"baseline": [row], "v": [dict(row, **{k: None})]})
        scores = compare({"baseline": [row], "v": [dict(row, mel_mae=1., wer_edits=1)]})
        self.assertEqual(scores["delta_vs_baseline"]["v"]["mel_mae"], -1.)
        self.assertAlmostEqual(scores["delta_vs_baseline"]["v"]["wer_pct"], 100 / 3)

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
            for name in ("DeWavLM-Omni.pt", "CFM.pt", "Vocoder_Mel-16k.pt", "v1.pt", "v2.pt"):
                (folder / name).write_text(name)
            for name, value in (("text", "a yes\nb hello\n"), ("utt2lang", "a eng\nb zho\n"),
                                ("wav.scp", "a a.wav\nb b.wav\n"),
                                ("spk1.scp", "a a-ref.wav\nb b-ref.wav\n")):
                (scp / name).write_text(value)
            for uid, sr in (("a", 8000), ("b", 48000)):
                clean = .2 * np.sin(np.arange(sr) * (2 * np.pi * 200 / sr))
                sf.write(folder / f"{uid}.wav", clean / 2, sr)
                sf.write(folder / f"{uid}-ref.wav", clean, sr)
            omni = folder / "DeWavLM-Omni.pt"
            with patch("stu_eval.__main__.DEFAULT_BASELINE", omni), \
                    patch.dict("stu_eval.__main__.TASKS", acoustic={"test": 2}), \
                    patch("stu_eval.__main__.Backend") as create:
                model = create.return_value
                model.enhance.side_effect = lambda x, seed: x * 2
                main(["--out", str(out), "--test-root", str(folder), "--weights", str(folder),
                      "--encoder", "v1", str(folder / "v1.pt"),
                      "--encoder", "v2", str(folder / "v2.pt"), "--smoke"])
                create.assert_called_once_with(omni, folder / "CFM.pt", folder / "Vocoder_Mel-16k.pt", "cpu")
                self.assertEqual(model.replace_encoder.call_count, 2)
                self.assertEqual(model.enhance.call_count, 6)
            result = json.loads((out / "results.json").read_text())
            self.assertIn("Mel MAE", (out / "results.md").read_text(encoding="utf-8"))
            self.assertEqual(result["baseline_name"], "omni")
            self.assertEqual(set(result["scores"]), {"noisy", "baseline", "v1", "v2"})
            self.assertEqual(result["count"], 2)
            self.assertEqual(set(result["by_language"]), {"eng", "zho"})
            self.assertEqual(result["delta_vs_baseline"]["v1"], {"mel_mae": 0.})
            for name in ("baseline", "v1", "v2"):
                self.assertEqual(sf.info(out / name / "00000.wav").samplerate, 16000)
                self.assertEqual(sf.info(out / name / "00001.wav").frames, 16000)

    def test_custom_cfm_vocoder_and_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            out = directory / "out"
            reference, cfm, vocoder, candidate = [
                directory / name for name in ("ref.pt", "step50000.ckpt", "vocal.pt", "model.pt")]
            for path in (reference, cfm, vocoder, candidate):
                path.write_text(path.name)
            argv = ["--baseline", str(reference), "--cfm", str(cfm), "--vocoder", str(vocoder),
                    "--encoder", "new", str(candidate), "--out", str(out)]
            with patch("stu_eval.__main__.Backend") as create, \
                    patch("stu_eval.__main__.inputs", return_value=[("a", None, None, "eng", "yes")]), \
                    patch("stu_eval.__main__.audio_pair", return_value=(torch.ones(3200), torch.ones(3200))):
                create.return_value.enhance.side_effect = lambda x, seed: x
                main(argv)
                create.assert_called_once_with(reference, cfm, vocoder, "cpu")
                create.return_value.replace_encoder.assert_called_once_with(candidate)
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["baseline_name"], "ref")
            self.assertEqual(cfg["encoders"]["baseline"]["sha256"], digest(reference))
            for name, path in [("cfm", cfm), ("vocoder", vocoder)]:
                self.assertEqual(cfg["backend"][name],
                                 dict(name=path.name, path=str(path), sha256=digest(path)))
            self.assertIn("ref", (out / "results.md").read_text(encoding="utf-8"))
            missing = directory / "missing.ckpt"
            with self.assertRaises(FileNotFoundError):
                main([*argv, "--out", str(directory / "next"), "--cfm", str(missing)])
