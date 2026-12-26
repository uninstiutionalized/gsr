"""CPU checks for gradient isolation, spectral critics and GAN state."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from models.auxiliary.cqt import ConstantQ
from models.auxiliary.gan import WaveGAN


class TestGAN(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_discriminator_accumulation(self):
        gan = WaveGAN({"adversarial": .01, "feature_matching": .02}, "cpu")
        real = torch.randn(1, 2048)
        fake = torch.randn(1, 2048, requires_grad=True)
        param = next(gan.module.parameters())
        before = param.detach().clone()
        for _ in range(2):
            gan.accumulate(real, fake, 2)
            terms, _ = gan.generator_terms(real, fake)
            (sum(terms.values()) / 2).backward()
            torch.testing.assert_close(param, before)
        gan.step(1e-4, 3.)
        self.assertEqual(gan.optimizer.state[param]["step"].item(), 1)
        self.assertIsNone(param.grad)
        self.assertFalse(torch.equal(before, param))

    def test_cqt(self):
        bank = ConstantQ(12, 128)
        wave = torch.randn(2, 2048, requires_grad=True)
        bands = bank(wave)
        self.assertEqual(len(bands), 7)
        self.assertTrue(all(b.shape == (2, 2, 16, 12) for b in bands))
        for octave in range(7):
            kernel = getattr(bank, f"octave_{octave}")
            self.assertFalse(kernel.requires_grad)
            self.assertTrue(torch.isfinite(kernel).all())
        sum(b.square().mean() for b in bands).backward()
        self.assertTrue(torch.isfinite(wave.grad).all() and wave.grad.norm() > 0)

    def test_alternating_steps(self):
        config = {"adversarial": .01, "feature_matching": .02, "lr_ratio": 1.0}
        gan = WaveGAN(config, "cpu")
        real = torch.randn(1, 2048, requires_grad=True)
        student = torch.randn(1, 1, 2048, requires_grad=True)
        generator = nn.Conv1d(1, 1, 3, padding=1)
        opt = torch.optim.AdamW(generator.parameters(), lr=1e-4)
        fake = generator(student)[:, 0]
        old_g = generator.weight.detach().clone()
        # Track an actual parameter of each discriminator family.
        families = gan.module.discrimiantor
        tracked = [next(d.parameters()) for d in families]
        old_d = [p.detach().clone() for p in tracked]
        d_loss = gan.update(real, fake, 1e-4, 3.)
        self.assertTrue(torch.isfinite(d_loss) and not d_loss.requires_grad)
        self.assertIsNone(student.grad)
        self.assertIsNone(real.grad)
        self.assertIsNone(generator.weight.grad)
        for before, after in zip(old_d, tracked):
            self.assertFalse(torch.equal(before, after))
        after_d = [p.detach().clone() for p in tracked]
        terms, _ = gan.generator_terms(real, fake)
        self.assertEqual(set(terms), {"adversarial", "feature_matching"})
        for v in terms.values():
            grad, = torch.autograd.grad(v, student, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        sum(gan.weights[k] * v for k, v in terms.items()).backward()
        opt.step()
        self.assertFalse(torch.equal(generator.weight, old_g))
        self.assertIsNone(real.grad)
        self.assertTrue(all(p.grad is None for p in gan.module.parameters()))
        for before, after in zip(after_d, tracked):
            self.assertTrue(torch.equal(before, after))
        gan.disc.eval()
        with self.assertRaises(RuntimeError):
            gan.update(real, fake, 1e-4, 3.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gan.pt"
            torch.save(gan.state_dict(), path)
            with torch.no_grad():
                tracked[0].zero_()
            gan.optimizer.state.clear()
            gan.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            self.assertTrue(torch.equal(tracked[0], after_d[0]))
            self.assertEqual(gan.optimizer.state[tracked[0]]["step"].item(), 1)


if __name__ == "__main__":
    unittest.main()
