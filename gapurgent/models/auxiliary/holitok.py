"""Offline 50 Hz -> 16 kHz clean decoder inspired by HoliTok / BigVGAN.

The student provides continuous frames directly. No VAE, audio skip connection
or external vocoder weights are needed. The fixed FIR around SnakeBeta uses
symmetric filtering, so the module does not claim streaming causality.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class FilteredSnakeBeta(nn.Module):
    """2x interpolation, channel-wise periodic nonlinearity, filtered decimation."""
    def __init__(self, channels):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.log_beta = nn.Parameter(torch.zeros(1, channels, 1))
        # Windowed sinc with cutoff at the original Nyquist, unit DC gain.
        t = torch.arange(12) - 5.5
        kernel = torch.sinc(t / 2) * torch.kaiser_window(12, periodic=False, beta=8.0)
        kernel = (kernel / kernel.sum()).view(1, 1, -1)
        self.register_buffer("fir", kernel.expand(channels, 1, -1).contiguous(),
                             persistent=False)

    def forward(self, x):
        channels = x.size(1)
        y = F.conv_transpose1d(F.pad(x, (6, 6), mode="replicate"), 2 * self.fir,
                               stride=2, padding=5, groups=channels)
        y = y + (self.log_alpha.exp() * y).sin().square() / self.log_beta.exp()
        return F.conv1d(y, self.fir, stride=2, padding=5, groups=channels)[..., 6:-6]


def left_conv(channels, kernel, dilation):
    return nn.Sequential(
        FilteredSnakeBeta(channels),
        nn.ConstantPad1d(((kernel - 1) * dilation, 0), 0.),
        nn.Conv1d(channels, channels, kernel, dilation=dilation, bias=False),
    )


class AMPBlock(nn.Module):
    """Three residual pairs at a fixed kernel size."""
    def __init__(self, channels, kernel):
        super().__init__()
        self.pairs = nn.ModuleList(
            nn.Sequential(left_conv(channels, kernel, d), left_conv(channels, kernel, 1))
            for d in (1, 3, 5)
        )

    def forward(self, x):
        for pair in self.pairs:
            x = x + pair(x)
        return x


class SynthesisStage(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.stride = stride
        self.up = nn.ConvTranspose1d(cin, cout, 2 * stride, stride, bias=False)
        # Each interior sample combines two input frames.
        nn.init.normal_(self.up.weight, std=(2 * cin) ** -0.5)
        self.blocks = nn.ModuleList(AMPBlock(cout, k) for k in (3, 7, 11))

    def forward(self, x):
        x = self.up(x)[..., :-self.stride]
        return sum(block(x) for block in self.blocks) / len(self.blocks)


class HoliTokWaveDecoder(nn.Module):
    """Six synthesis stages adapted to a 320-sample student hop."""
    strides = (5, 4, 2, 2, 2, 2)

    def __init__(self, dim, upsample_initial_channel=1536):
        super().__init__()
        if upsample_initial_channel not in (512, 1536):
            raise ValueError("Expected 1536 channels or the legacy 512-channel decoder")
        self.channels = tuple(upsample_initial_channel // (2 ** i) for i in range(7))
        # With our 320-sample hop, use the input projection to reach the
        # paper's ~128M decoder budget. Preserve the legacy 512 preset exactly.
        kernel = 9 if upsample_initial_channel == 1536 else 7
        self.pre_pad = (kernel - 3, 2)
        self.pre = nn.Conv1d(dim, self.channels[0], kernel, bias=False)
        self.stages = nn.ModuleList(
            SynthesisStage(cin, cout, stride)
            for cin, cout, stride in zip(self.channels, self.channels[1:], self.strides)
        )
        self.post = nn.Sequential(
            FilteredSnakeBeta(self.channels[-1]),
            nn.ConstantPad1d((6, 0), 0.),
            nn.Conv1d(self.channels[-1], 1, 7, bias=False),
        )

    def forward(self, z, length):
        frames = z.size(1)
        if length // 320 != frames or not frames:
            raise ValueError(f"Incompatible frame count {frames} and sample length {length}")
        x = z.transpose(1, 2)
        if length % 320:
            x = F.pad(x, (0, 1), mode="replicate")
        x = self.pre(F.pad(x, self.pre_pad))
        for stage in self.stages:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(stage, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = stage(x)
        return self.post(x)[:, 0, :length]
