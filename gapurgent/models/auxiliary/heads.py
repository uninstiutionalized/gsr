"""Task-specific projections from a common noisy student representation."""
import torch
from torch import nn

from .tasks import SupervisedHeads
from .waveform import WaveDecoder
from .holitok import HoliTokWaveDecoder


class PredictionHeads(nn.Module):
    feature_version = "ln_mlp_cosine_v2"

    def __init__(self, dim, targets, tasks=None):
        super().__init__()
        self.proj = nn.ModuleDict()
        for name, size in targets.dims.items():
            width = dim * 2 if name == "speaker" else dim
            # One independent projector per teacher. Match the student width
            # (1024 for WavLM-Large) even for pooled mean + std inputs.
            self.proj[name] = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, dim),
                nn.GELU(),
                nn.Linear(dim, size),
            )
        self.wave = None
        if {"waveform", "mel"}.intersection(targets.weights):
            kind = getattr(targets, "wave_decoder", None) or "bilstm"
            if kind == "holitok_16k":
                self.wave = HoliTokWaveDecoder(dim, targets.upsample_initial_channel)
            else:
                self.wave = WaveDecoder(dim)

        self.tasks = SupervisedHeads(dim, tasks) if tasks else None

    def forward(self, z, length, info=None):
        out = {}
        for name, head in self.proj.items():
            x = z
            if name == "speaker":
                x = torch.cat((z.mean(1), z.std(1, unbiased=False)), dim=-1)
            out[name] = head(x)
        if self.wave is not None:
            out["waveform"] = self.wave(z, length)
        if self.tasks is not None and info is not None:
            out["supervised"] = self.tasks(z, info)
        return out
