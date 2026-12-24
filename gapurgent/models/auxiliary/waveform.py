"""Clean waveform reconstruction for the 16 kHz WavLM student."""
from torch import nn
from torch.nn import functional as F


class WaveDecoder(nn.Module):
    """BiLSTM followed by the inverse of the seven WavLM analysis strides."""
    # (kernel, stride) in synthesis order. The raw length is 320*T + 80.
    stages = ((2, 2), (2, 2), (3, 2), (3, 2), (3, 2), (3, 2), (10, 5))
    channels = (256, 128, 64, 32, 16, 8, 4, 1)

    def __init__(self, dim):
        super().__init__()
        self.rnn = nn.LSTM(dim, 128, bidirectional=True, batch_first=True)
        layers = []
        for i, (kernel, stride) in enumerate(self.stages):
            layers.append(nn.ConvTranspose1d(self.channels[i], self.channels[i + 1], kernel, stride))
            if i < len(self.stages) - 1:
                layers.append(nn.GELU())
        self.decoder = nn.Sequential(*layers)
        # Default tiny kernels followed by six GELUs attenuate the signal at z.
        for layer in self.decoder:
            if isinstance(layer, nn.ConvTranspose1d):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="linear")
                nn.init.zeros_(layer.bias)

    def forward(self, z, length):
        """Decode [B,T,D] at 50 Hz to [B,length] at 16 kHz."""
        if length // 320 != z.size(1) or z.size(1) == 0:
            raise ValueError(f"Expected {length // 320} nonempty frames, got {z.size(1)}")
        x, _ = self.rnn(z)
        # WavLM_feat pads/crops to T*320 + 80. Never stretch the target in time.
        if length > x.size(1) * 320 + 80:
            x = F.pad(x.transpose(1, 2), (0, 1), mode="replicate").transpose(1, 2)
        return self.decoder(x.transpose(1, 2))[:, 0, :length]
