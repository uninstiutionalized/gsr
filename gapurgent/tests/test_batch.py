"""Check DeWavLM training volume and accumulation without audio or weights."""
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from train.train_dewavlm import Trainer, accumulation_steps


class ToyDataset(TensorDataset):
    def sample_data_per_epoch(self):
        pass


class ToyModel(torch.nn.Linear):
    def forward(self, x, mask):
        return super().forward(x)


class TestBatch(unittest.TestCase):
    def test_noise_invariance(self):
        t = Trainer.__new__(Trainer)
        t.heads = None
        t.teacher = lambda x, mask: x
        t.loss_func = torch.nn.MSELoss()
        t.config = Mock(noise_invariance_weight=0.25)
        clean = torch.tensor([-1., 1.])
        a, b = [torch.zeros_like(clean, requires_grad=True) for _ in range(2)]
        loss, terms = t._objective(a, clean, second_feat=b)
        self.assertEqual(terms["noise_invariance"].item(), 0.)
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        for view in (a, b):
            torch.testing.assert_close(view.grad, -clean / 2)
        loss, terms = t._objective(clean, clean, second_feat=-clean)
        self.assertEqual(terms["noise_invariance"].item(), 4.)
        self.assertEqual(loss.item(), 3.)
        baseline, terms = t._objective(clean, clean)
        self.assertEqual(baseline.item(), 0.)
        self.assertNotIn("noise_invariance", terms)

    def test_two_rank_volume(self):
        root = Path(__file__).resolve().parents[1]
        for suffix in ("", "_full_urgent"):
            cfg = yaml.safe_load((root / f"configs/d14_dewavlm{suffix}.yaml").read_text())
            data, trainer = cfg["train_dataset"], cfg["trainer"]
            dataset = range(data["num_per_epoch"])
            sampler = DistributedSampler(dataset, num_replicas=2, rank=0)
            loader = DataLoader(dataset, sampler=sampler, **cfg["train_dataloader"])
            accum = accumulation_steps(loader, 2, trainer["global_batch_size"])
            self.assertEqual((loader.batch_size, len(loader), accum), (20, 1000, 2))
            updates = len(loader) // accum * trainer["epochs"]
            self.assertEqual(updates, 100_000)
            self.assertEqual(updates * 2 * loader.batch_size * accum * data["wav_len"], 32_000_000)
            self.assertEqual(cfg["validation_dataloader"]["batch_size"], 1)

    def test_accumulated_gradients_match_full_batch(self):
        torch.manual_seed(7)
        x, y = torch.randn(80, 3), torch.randn(80, 3)
        dataset = ToyDataset(x, y, torch.arange(80))
        t = Trainer.__new__(Trainer)
        t.model, t.teacher = ToyModel(3, 3), ToyModel(3, 3)
        ref = ToyModel(3, 3)
        ref.load_state_dict(t.model.state_dict())
        t.loss_func = torch.nn.MSELoss()
        t.heads = t.gan = None
        t.train_dataloader = DataLoader(dataset, batch_size=20, drop_last=True)
        t.accum_steps = accumulation_steps(t.train_dataloader, 1, 40)
        t.rank, t.world_size, t.device = 0, 1, torch.device("cpu")
        t.writer, t.epochs, t.start_epoch = Mock(), 1, 1
        t.clip_grad_norm_value = 3.
        t.optimizer = torch.optim.SGD(t.model.parameters(), lr=.1)
        t.scheduler = torch.optim.lr_scheduler.StepLR(t.optimizer, 1, gamma=.5)
        t._train_epoch(1)
        self.assertEqual(t.scheduler.last_epoch, 2)
        for i, lr in enumerate((.1, .05)):
            sl = slice(i * 40, (i + 1) * 40)
            opt = torch.optim.SGD(ref.parameters(), lr=lr)
            opt.zero_grad()
            t.loss_func(ref(x[sl], True), t.teacher(y[sl], False).detach()).backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 3.)
            opt.step()
        torch.testing.assert_close(t.model.state_dict(), ref.state_dict())

    def test_partial_batches(self):
        loader = DataLoader(range(60), batch_size=20, drop_last=True)
        self.assertEqual(accumulation_steps(loader, 1, None), 1)
        with self.assertRaises(ValueError):
            accumulation_steps(loader, 2, 80)
        with self.assertRaises(ValueError):
            accumulation_steps(loader, 3, 80)
