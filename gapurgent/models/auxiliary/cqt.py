"""Differentiable, octave-wise sub-band CQT discriminators for 16 kHz speech."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class ConstantQ(nn.Module):
    """Real/imaginary constant-Q filters, packed separately for each octave.

    Grouping by octave avoids padding every filter to the lowest frequency's
    window length. Fixed kernels still allow gradients back to the waveform.
    """
    def __init__(self, bins, hop, octaves=7, fmin=55., sample_rate=16000):
        super().__init__()
        if bins < 1 or hop < 1 or fmin * 2 ** octaves > sample_rate / 2:
            raise ValueError("Invalid CQT resolution or frequency range")
        self.hop = hop
        self.octaves = octaves
        q = 1. / (2 ** (1. / bins) - 1.)
        for octave in range(octaves):
            freq = fmin * 2 ** (octave + torch.arange(bins, dtype=torch.float64) / bins)
            half = torch.ceil(q * sample_rate / (2 * freq)).long()
            radius = int(half.max())
            t = torch.arange(-radius, radius + 1, dtype=torch.float64)
            window = (1 + torch.cos(math.pi * (t / half[:, None]).clamp(-1, 1))) / 2
            window = F.normalize(window, dim=1)
            phase = 2 * math.pi * freq[:, None] * t / sample_rate
            filters = torch.cat((window * phase.cos(), -window * phase.sin()))
            self.register_buffer(f"octave_{octave}", filters[:, None].float(), persistent=False)

    def forward(self, wav):
        if wav.ndim == 2:
            wav = wav.unsqueeze(1)
        result = []
        for octave in range(self.octaves):
            kernel = getattr(self, f"octave_{octave}")
            coeff = F.conv1d(wav, kernel, stride=self.hop, padding=kernel.size(-1) // 2)
            result.append(coeff.unflatten(1, (2, -1)).transpose(2, 3))
        return result  # list of [B, 2, time, bins_per_octave]


class SubbandCQTDiscriminator(nn.Module):
    """Separate octave projections followed by joint time-frequency scoring."""
    def __init__(self, bins, hop):
        super().__init__()
        self.cqt = ConstantQ(bins, hop)
        self.subbands = nn.ModuleList(
            weight_norm(nn.Conv2d(2, 16, (3, 3), padding=1))
            for _ in range(self.cqt.octaves)
        )
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, (3, 5), stride=(1, 2), padding=(1, 2)))
            for a, b in [(16, 32), (32, 64), (64, 128)]
        )
        self.score = weight_norm(nn.Conv2d(128, 1, 3, padding=1))

    def forward(self, wav):
        bands = self.cqt(wav)
        x = torch.cat([conv(b) for conv, b in zip(self.subbands, bands)], dim=-1)
        x = F.leaky_relu(x, 0.1)
        features = [x]
        for layer in self.convs:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.score(x), features


class MultiScaleCQT(nn.Module):
    def __init__(self, scales=((12, 128), (24, 256), (36, 512))):
        super().__init__()
        self.discriminators = nn.ModuleList(
            SubbandCQTDiscriminator(bins, hop) for bins, hop in scales
        )

    def forward(self, real, fake):
        scores_r, scores_f, features_r, features_f = [], [], [], []
        for disc in self.discriminators:
            r, rf = disc(real)
            f, ff = disc(fake)
            scores_r.append(r)
            scores_f.append(f)
            features_r.append(rf)
            features_f.append(ff)
        return scores_r, scores_f, features_r, features_f
