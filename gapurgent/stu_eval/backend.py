"""Use GSR's frozen L24 encoder, a fixed CFM and a Mel vocoder for downstream evaluation."""
import hashlib

import torch
import torch.nn.functional as F

from models.stu_cfm import build_cfm, condition, load_encoder, load_vocoder


def seed_for(uid, seed):
    key = f"{seed}:{uid}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**31)


class Backend:
    def __init__(self, encoder_path, cfm_path, vocoder_path, device):
        self.device = torch.device(device)
        self.encoder = load_encoder(encoder_path, self.device)
        self.cfm = build_cfm(cfm_path).requires_grad_(False).eval().to(self.device)
        self.vocoder = load_vocoder(vocoder_path, self.device)

    def replace_encoder(self, path):
        self.encoder = load_encoder(path, self.device)

    @torch.inference_mode()
    def enhance(self, noisy, seed):
        if noisy.ndim != 1 or not 640 < noisy.numel() < 6000 * 320:
            raise ValueError("Expected mono 16 kHz audio with 641..1919999 samples")
        x = noisy[None].to(self.device)
        # CFM starts at random Gaussian noise. Pair the same draw across encoders.
        devices = [x.device.index] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    torch.cuda.manual_seed(seed)
            wave, _ = self.cfm.sample(cond=x, cond_noisy=x, text=condition(self.encoder, x),
                                      no_ref_audio=True, vocoder=self.vocoder, steps=8,
                                      cfg_strength=.5, sway_sampling_coef=-1.)
        y = wave.squeeze(1)
        y = F.pad(y, (0, x.size(-1) - y.size(-1)))
        if y.shape != x.shape or not torch.isfinite(y).all() or not y.abs().max():
            raise ValueError("CFM returned invalid or silent audio")
        return (y[0] / (y.abs().max() + 1e-8) * x.abs().max()).cpu()
