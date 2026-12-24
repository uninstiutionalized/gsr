"""CPU tests without teacher checkpoint dependencies."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from models.auxiliary import CleanTargets, PredictionHeads, auxiliary_losses
from train.train_dewavlm import Trainer


class FakeWavLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_layer = 24
        self.cfg = SimpleNamespace(encoder_embed_dim=16)
        self.scale = nn.Parameter(torch.ones(()))
        self.calls = 0

    def forward(self, x, mask):
        assert not mask
        self.calls += 1
        z = self.scale * x.reshape(len(x), -1, 320)[:, :, :16]
        if isinstance(self.output_layer, int):
            return z
        return [z, z + 1, z + 23]


class TestHeads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.clean = torch.randn(2, 16000, requires_grad=True)
        self.z = torch.randn(2, 50, 16, requires_grad=True)
        self.t = Trainer.__new__(Trainer)
        self.t.loss_func = nn.MSELoss()
        self.t.teacher = FakeWavLM()
        self.t.heads = None
        self.t.gan = None

    def test_baseline(self):
        loss, parts = self.t._objective(self.z, self.clean)
        self.assertEqual(list(parts), ["layer24"])
        expected = self.clean.reshape(2, 50, 320)[:, :, :16]
        torch.testing.assert_close(loss, (self.z - expected).square().mean())
        loss.backward()
        self.assertIsNone(self.clean.grad)

    def test_combination(self):
        weights = {"layer1": .1, "layer23": .2, "waveform": .3}
        teacher = self.t.teacher
        self.t.teacher = CleanTargets(teacher, SimpleNamespace(weights=weights))
        self.t.heads = PredictionHeads(16, self.t.teacher)
        loss, parts = self.t._objective(self.z, self.clean)
        self.assertEqual(teacher.output_layer, [24, 1, 23])
        self.assertEqual(teacher.calls, 1)
        self.assertFalse(teacher.training or teacher.scale.requires_grad)
        torch.testing.assert_close(loss, parts["layer24"] + sum(
            w * parts[name] for name, w in weights.items()))
        loss.backward()
        self.assertIsNone(self.clean.grad)
        for p in self.t.heads.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        for n in (16000, 16080, 16200, 64000):
            pred = self.t.heads.wave(torch.randn(1, n // 320, 16), n)
            self.assertEqual(pred.shape, (1, n))

    def test_waveform_only(self):
        weights = {"waveform": 1.0}
        teacher = CleanTargets(FakeWavLM(), SimpleNamespace(weights=weights))
        heads = PredictionHeads(16, teacher)
        self.assertFalse(heads.proj)
        _, targets = teacher(self.clean)
        self.assertFalse(targets["waveform"].requires_grad)
        pred = heads(self.z, 16000)
        self.assertEqual(list(pred), ["waveform"])
        wave = heads.wave
        self.assertTrue(wave.rnn.bidirectional)
        layers = [m for m in wave.decoder if isinstance(m, nn.ConvTranspose1d)]
        self.assertEqual([m.stride[0] for m in layers], [2, 2, 2, 2, 2, 2, 5])
        with torch.no_grad():
            raw = wave.decoder(wave.rnn(self.z)[0].transpose(1, 2))
            self.assertEqual(raw.shape, (2, 1, 16080))
            torch.testing.assert_close(pred["waveform"], raw[:, 0, :16000])
        loss = auxiliary_losses(pred, targets)["waveform"]
        grad, = torch.autograd.grad(loss, self.z)
        self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        with self.assertRaises(ValueError):
            wave(self.z, 32000)

    def test_holitok_wave(self):
        from models.auxiliary.holitok import HoliTokWaveDecoder, FilteredSnakeBeta

        weights = {"mel": .1}
        teacher = CleanTargets(FakeWavLM(), SimpleNamespace(
            weights=weights, wave_decoder="holitok_16k"))
        heads = PredictionHeads(16, teacher)
        self.assertIsInstance(heads.wave, HoliTokWaveDecoder)
        self.assertEqual(heads.wave.strides, (5, 4, 2, 2, 2, 2))
        activation = FilteredSnakeBeta(3)
        ones = torch.ones(2, 3, 47)
        torch.testing.assert_close(activation(ones), ones + ones.sin().square(),
                                   rtol=2e-5, atol=2e-5)
        z = torch.randn(2, 6, 16, requires_grad=True)
        length = 6 * 320 + 17
        pred = heads(z, length)
        self.assertEqual(pred["waveform"].shape, (2, length))
        targets = {"waveform": torch.randn(2, length)}
        terms = auxiliary_losses(pred, targets, weights)
        self.assertEqual(list(terms), ["mel"])
        self.assertGreater(terms["mel"].item(), 0.)
        terms["mel"].backward()
        self.assertTrue(torch.isfinite(z.grad).all() and z.grad.norm() > 0)
        for name, param in heads.named_parameters():
            self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all(), name)
        with torch.no_grad():
            heads.eval()
            torch.testing.assert_close(heads(z, length)["waveform"], pred["waveform"])
            terms = auxiliary_losses(pred, pred, {"mel": .1, "waveform": .1})
            self.assertEqual(set(terms), {"mel", "waveform"})
            self.assertEqual(sum(terms.values()).item(), 0.)

    def test_invalid_decoder(self):
        for weights, name in [({"layer23": .1}, "holitok_16k"), ({"mel": .1}, "typo")]:
            with self.assertRaises(ValueError):
                CleanTargets(FakeWavLM(), SimpleNamespace(weights=weights, wave_decoder=name))

    def test_task_heads(self):
        dims = {"speaker": 192, "whisper": 32}
        heads = PredictionHeads(16, SimpleNamespace(dims=dims, weights=dims))
        pred = heads(self.z, 16000)
        targets = {"speaker": torch.randn(2, 192), "whisper": torch.randn(2, 51, 32)}
        for loss in auxiliary_losses(pred, targets).values():
            grad, = torch.autograd.grad(loss, self.z, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_feature_projectors(self):
        dims = {"layer1": 1024, "layer23": 1024, "whisper": 1280, "speaker": 192}
        heads = PredictionHeads(1024, SimpleNamespace(dims=dims, weights=dims))
        z = torch.randn(2, 3, 1024)
        pred = heads(z, 960)
        params = set()
        for name, size in dims.items():
            proj = heads.proj[name]
            x = z if name != "speaker" else torch.cat(
                (z.mean(1), z.std(1, unbiased=False)), dim=-1)
            self.assertEqual([type(m) for m in proj],
                             [nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear])
            self.assertEqual(proj[0].normalized_shape, (x.size(-1),))
            self.assertEqual(proj[1].weight.shape, (1024, x.size(-1)))
            self.assertEqual(proj[3].weight.shape, (size, 1024))
            torch.testing.assert_close(pred[name], proj(x))
            self.assertTrue(params.isdisjoint(proj.parameters()))
            params.update(proj.parameters())

    def test_cosine_for_all_feature_targets(self):
        # Positive rescaling preserves cosine, but changes MSE and waveform L1.
        x = torch.tensor([[[3., 4.], [1., 0.]]])
        pred = {name: x for name in ("layer1", "layer23", "whisper")}
        pred["speaker"] = x[:, 0]
        pred["waveform"] = x[:, 0]
        losses = auxiliary_losses(pred, {k: 2 * v for k, v in pred.items()})
        for name in pred:
            expected = 3.5 if name == "waveform" else 0.
            self.assertAlmostEqual(losses[name].item(), expected, places=6)

    def test_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path

        t = self.t
        t.model = nn.Linear(8, 16)
        t.heads = PredictionHeads(16, SimpleNamespace(dims={"layer1": 16}, weights={"layer1": .1}))
        t.aux = {"weights": {"layer1": 0.1}, "feature_version": t.heads.feature_version}
        t.world_size, t.rank, t.device = 1, 0, "cpu"
        t.best_score = float("inf")
        t.optimizer = torch.optim.AdamW([*t.model.parameters(), *t.heads.parameters()])
        t.scheduler = torch.optim.lr_scheduler.StepLR(t.optimizer, step_size=2)
        t.heads(t.model(torch.randn(3, 1, 8)), 320)["layer1"].sum().backward()
        t.optimizer.step()
        t.scheduler.step()
        expected = t.heads.proj["layer1"][1].weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            t.checkpoint_path = tmp
            t._save_checkpoint(1, 0.3)
            raw = torch.load(Path(tmp) / "best_model.tar", weights_only=True)
            nn.Linear(8, 16).load_state_dict(raw["model"], strict=True)
            with torch.no_grad():
                t.heads.proj["layer1"][1].weight.zero_()
            t._resume_checkpoint()
            torch.testing.assert_close(t.heads.proj["layer1"][1].weight, expected)
            self.assertEqual(t.start_epoch, 2)
            t.aux = {"weights": {"layer1": 0.1}}
            with self.assertRaises(ValueError):
                t._resume_checkpoint()

    def test_invalid(self):
        for weights in ({}, {"typo": 1}, {"layer1": -1}, {"waveform": float("nan")}):
            with self.assertRaises(ValueError):
                CleanTargets(FakeWavLM(), SimpleNamespace(weights=weights))


if __name__ == "__main__":
    unittest.main()
