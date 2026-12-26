"""Alternating least-squares GAN training for the DeWavLM waveform branch."""
import math

import torch
from torch.nn.parallel import DistributedDataParallel

from models.vocoder.discriminators import CombinedDiscriminator, MultiPeriodDiscriminator
from utils.loss_gan import feature_loss, generator_loss
from .cqt import MultiScaleCQT


def discriminator_loss(real_scores, fake_scores):
    # Sum over all critics, without a device synchronization per score.
    return sum((r - 1).square().mean() + f.square().mean()
               for r, f in zip(real_scores, fake_scores))


class WaveGAN:
    """Owns only the critics and their optimizer. The trainer owns the generator."""
    def __init__(self, config, device, ddp_rank=None):
        self.weights = {key: float(config[key]) for key in ("adversarial", "feature_matching")}
        self.lr_ratio = float(config.get("lr_ratio", 1.0))
        if not all(math.isfinite(x) and x > 0 for x in [*self.weights.values(), self.lr_ratio]):
            raise ValueError("Expected positive GAN weights and lr_ratio")
        self.module = CombinedDiscriminator([
            MultiPeriodDiscriminator(channel_mult=0.5),
            MultiScaleCQT(),
        ]).to(device)
        self.disc = self.module
        if ddp_rank is not None:
            self.disc = DistributedDataParallel(self.module, device_ids=[ddp_rank],
                                                broadcast_buffers=False)
        self.optimizer = torch.optim.AdamW(self.disc.parameters(), lr=0., betas=(0.8, 0.99),
                                           weight_decay=0.01)

    def update(self, real, fake, generator_lr, clip):
        """One discriminator step on detached waveforms, before computing G losses."""
        loss = self.accumulate(real, fake, 1)
        self.step(generator_lr, clip)
        return loss

    def accumulate(self, real, fake, steps):
        if not self.disc.training or not torch.is_grad_enabled():
            raise RuntimeError("Discriminator updates are only allowed during training")
        r, f, _, _ = self.disc(real.detach(), fake.detach())
        loss = discriminator_loss(r, f)
        (loss / steps).backward()
        return loss.detach()

    def step(self, generator_lr, clip):
        for group in self.optimizer.param_groups:
            group["lr"] = generator_lr * self.lr_ratio
        torch.nn.utils.clip_grad_norm_(self.disc.parameters(), clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def generator_terms(self, real, fake):
        """Freeze D parameters, preserving gradients through D(fake) to G."""
        self.module.requires_grad_(False)
        try:
            # Use the unwrapped D here: only D's update has distributed gradients.
            r, f, rf, ff = self.module(real.detach(), fake)
            terms = {"adversarial": generator_loss(f)[0],
                     "feature_matching": feature_loss(rf, ff)}
            with torch.no_grad():
                metric = discriminator_loss(r, f)
        finally:
            self.module.requires_grad_(True)
        return terms, metric

    def state_dict(self):
        return {"discriminator": self.module.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        self.module.load_state_dict(state["discriminator"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
