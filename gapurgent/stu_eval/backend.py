"""One fixed Cisco StuPASE generator and a replaceable frozen GSR encoder."""
import hashlib
from pathlib import Path
import sys

import torch

from .assets import HASHES, SOURCE, check, check_source


def seed_for(uid, seed):
    key = f"{seed}:{uid}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**31)


def upstream():
    check_source()
    # The Cisco tree has its own 'models'. Keep imports separate from GAP's models.
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from stupase.models.stupase import StuPASE
    return StuPASE


def validate_encoder(encoder):
    cfg = encoder.cfg
    if cfg.encoder_layers != 24 or cfg.encoder_embed_dim != 1024 or encoder.output_layer != 24:
        raise ValueError("Expected a WavLM-Large L24 export (24 layers, 1024 channels)")


class Backend:
    def __init__(self, weights, device):
        self.device = torch.device(device)
        for name, sha in HASHES.items():
            check(weights / name, sha)
        self.model = upstream()(
            dewavlm_ckpt_path=str(weights / "DeWavLM-R.pt"),
            cfm_ckpt_path=str(weights / "CFM.pt"),
            vocoder_ckpt_path=str(weights / "Vocoder_Mel-16k.pt"),
        ).requires_grad_(False).eval().to(self.device)
        validate_encoder(self.model.dewavlm)

    def replace_encoder(self, path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        # Official loader strictly loads cfg/model and applies its own L24 normalization.
        encoder = type(self.model.dewavlm)(str(path))
        validate_encoder(encoder)
        self.model.dewavlm = encoder.requires_grad_(False).eval().to(self.device)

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
            y = self.model(x, steps=8, cfg_strength=0.5, sway_sampling_coef=-1.0)
        if y.shape != x.shape or not torch.isfinite(y).all() or not y.abs().max():
            raise ValueError("StuPASE returned invalid or silent audio")
        return (y[0] / (y.abs().max() + 1e-8) * x.abs().max()).cpu()
