"""CPU checks for the frozen GSR encoder and the real, reduced-size Cisco flow."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch
from torch import nn

from models import stu_cfm
from train.train_cfm import epoch_loss, recipe


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(encoder_layers=24, encoder_embed_dim=1024)
        self.proj = nn.Linear(320, 1024)

    def forward(self, wave, mask=True):
        self.seen = (wave, mask, torch.is_grad_enabled())
        return self.proj(wave.unfold(-1, 320, 320))


class TestTrainingRecipe(TestCase):
    def test_use_gsr_data_without_distillation_or_vocoder(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for name, pipeline in [("d14_dewavlm", "dream"), ("d14_dewavlm_full_urgent", "urgent")]:
            cfg = recipe(configs / f"{name}.yaml", configs / "stu_cfm.yaml")
            self.assertEqual(cfg.encoder, "../weights/gap/DeWavLM-Omni.pt")
            self.assertIsNone(cfg.init_cfm)
            self.assertFalse({"teacher_config", "student_config", "vocoder_config"} & set(cfg))
            self.assertEqual(cfg.train_dataset.pipeline, pipeline)
            self.assertEqual(cfg.train_dataset.wav_len, 4)
            self.assertFalse(cfg.train_dataloader.persistent_workers)
            self.assertTrue(Path(cfg.trainer.exp_path).name.startswith("cfm"))

    def test_overlay_is_isolated(self):
        base = Path(__file__).resolve().parents[1] / "configs/d14_dewavlm.yaml"
        with TemporaryDirectory() as d:
            overlay = Path(d) / "flow.yaml"
            overlay.write_text("encoder: student.pt\ninit_cfm: flow.pt\noverrides: {trainer: {epochs: 3}}")
            cfg = recipe(base, overlay)
            self.assertEqual((cfg.encoder, cfg.init_cfm, cfg.trainer.epochs), ("student.pt", "flow.pt", 3))
            overlay.write_text("encoder: student.pt\noverrides: {samplerate: 48000}")
            with self.assertRaises(ValueError):
                recipe(base, overlay)


class TestGsrCondition(TestCase):
    def test_frozen_l24_and_wrong_encoder(self):
        encoder = TinyEncoder()
        path = Path(__file__)
        with patch.object(stu_cfm, "WavLM_feat", return_value=encoder) as ctor:
            loaded = stu_cfm.load_encoder(path, "cpu")
            ctor.assert_called_once_with(str(path), output_layer=24, frozen=True)
            self.assertFalse(loaded.training)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            encoder.cfg.encoder_embed_dim = 768
            with self.assertRaises(ValueError):
                stu_cfm.load_encoder(path, "cpu")

    def test_aligned_mono_required(self):
        encoder, flow = Mock(), Mock()
        x = torch.zeros(2, 1, 3200)
        for y in (x[..., :-1], x[:1], x.expand(-1, 2, -1)):
            with self.assertRaises(ValueError):
                stu_cfm.flow_loss(flow, encoder, x, y)
        encoder.assert_not_called()
        flow.assert_not_called()


@skipUnless((stu_cfm.SOURCE / "stupase/models/flow/cfm.py").is_file(),
            "Initialize the reference/pase submodule to test the official CFM")
class TestStuCfm(TestCase):
    def setUp(self):
        self.cfg = dict(
            dit_kwargs=dict(dim=64, depth=1, heads=1, ff_mult=2, text_dim=64,
                            text_in_dim=1024, mel_dim=100, conv_layers=1),
            mel_spec_kwargs=dict(target_sample_rate=16000, n_mel_channels=100,
                                 hop_length=320, win_length=1280, n_fft=1280),
            audio_drop_prob=0., cond_drop_prob=0.)
        self.cfm = stu_cfm.build_cfm(cfg=self.cfg)

    def test_flow_update_and_checkpoint(self):
        encoder = TinyEncoder().eval()
        self.assertTrue(self.cfm.training)
        target, noisy = torch.randn(2, 3200), torch.randn(2, 1, 3200)
        optimizer = torch.optim.Adam(self.cfm.parameters(), lr=1e-4)
        before = [p.detach().clone() for p in self.cfm.parameters()]
        calls = []
        hook = self.cfm.register_forward_pre_hook(lambda _, args: calls.append(args))
        try:
            loss = stu_cfm.flow_loss(self.cfm, encoder, noisy, target)
        finally:
            hook.remove()
        wave, mask, grad_enabled = encoder.seen
        torch.testing.assert_close(wave, noisy[:, 0])
        self.assertFalse(mask)
        self.assertFalse(grad_enabled)
        clean_in, noisy_in, condition = calls[0]
        torch.testing.assert_close(clean_in, target)
        torch.testing.assert_close(noisy_in, noisy[:, 0])
        self.assertEqual(condition.shape, (2, 10, 1024))
        self.assertFalse(condition.requires_grad)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertTrue(any(not torch.equal(a, b)
                            for a, b in zip(before, self.cfm.parameters())))
        with TemporaryDirectory() as d:
            file = Path(d) / "cfm.pt"
            state = dict(cfg=self.cfg, model=self.cfm.state_dict())
            for extra in ({}, dict(optimizer=optimizer.state_dict(), step=1)):
                torch.save(dict(state, **extra), file)
                restored = stu_cfm.build_cfm(file)
                self.assertTrue(restored.training)
                torch.testing.assert_close(restored.state_dict(), state["model"])

    def test_accumulated_updates_and_fixed_validation(self):
        encoder, writer = TinyEncoder().eval(), Mock()
        pairs = [(torch.randn(3200), torch.randn(3200), {"fs": 16000}) for _ in range(4)]

        class Pairs(list):
            def sample_data_per_epoch(self):
                self.rng = torch.rand(1)

        loader = torch.utils.data.DataLoader(Pairs(pairs), batch_size=1)
        opt = torch.optim.SGD(self.cfm.parameters(), lr=.01)
        schedule = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=.5)
        epoch_loss(self.cfm, encoder, loader, "cpu", 1, 0, writer,
                   opt=opt, schedule=schedule, accumulation=2)
        self.assertEqual(schedule.last_epoch, 2)
        lrs = [c.args[1:] for c in writer.add_scalar.call_args_list if c.args[0] == "train/lr"]
        self.assertEqual(lrs, [(.01, 1), (.005, 2)])
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        losses = [epoch_loss(self.cfm, encoder, loader, "cpu", e, 0, None) for e in (1, 2)]
        self.assertEqual(losses[0], losses[1])

    def test_reject_ambiguous_or_incomplete_weights(self):
        with TemporaryDirectory() as d:
            file = Path(d) / "broken.pt"
            state = self.cfm.state_dict()
            state.pop(next(iter(state)))
            torch.save(dict(cfg=self.cfg, model=state), file)
            with self.assertRaises(ValueError):
                stu_cfm.build_cfm(file, cfg=self.cfg)
            with self.assertRaises(RuntimeError):
                stu_cfm.build_cfm(file)
