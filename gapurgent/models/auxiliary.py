"""Optional training-only prediction heads on continuous DeWavLM frames."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def speaker_fbank(clean):
    """Match pyannote WeSpeaker's mono 16 kHz front end."""
    from torchaudio.compliance.kaldi import fbank

    def extract(wav):
        return fbank(wav, num_mel_bins=80, window_type="hamming", dither=0.0,
                     frame_length=25, frame_shift=10, sample_frequency=16000)

    x = torch.vmap(extract)(clean[:, None] * 32768)
    return x - x.mean(dim=1, keepdim=True)


class WhisperFrames(nn.Module):
    """Frozen OpenAI Whisper encoder with positional embeddings for the actual clip."""
    def __init__(self, path):
        super().__init__()
        from whisper.model import AudioEncoder

        state = torch.load(path, map_location="cpu", weights_only=True)
        d = state["dims"]
        self.n_mels = d["n_mels"]
        self.dim = d["n_audio_state"]
        self.encoder = AudioEncoder(self.n_mels, d["n_audio_ctx"], self.dim,
                                    d["n_audio_head"], d["n_audio_layer"])
        weights = {k.removeprefix("encoder."): v for k, v in
                   state["model_state_dict"].items() if k.startswith("encoder.")}
        self.encoder.load_state_dict(weights)

    def forward(self, clean):
        from whisper import log_mel_spectrogram

        enc = self.encoder
        # Independent dynamic range per utterance, even for mixed loudness.
        mel = torch.stack([log_mel_spectrogram(w, n_mels=self.n_mels) for w in clean])
        x = F.gelu(enc.conv1(mel))
        x = F.gelu(enc.conv2(x)).transpose(1, 2)
        if x.size(1) > len(enc.positional_embedding):
            raise ValueError("Whisper context exceeded, use clips up to 30 s")
        x = (x + enc.positional_embedding[:x.size(1)]).to(x.dtype)
        for block in enc.blocks:
            x = block(x)
        return enc.ln_post(x)


class CleanTargets(nn.Module):
    """One shared WavLM forward plus only the selected external teachers."""
    def __init__(self, teacher, config):
        super().__init__()
        self.wavlm = teacher
        self.weights = dict(config.weights)
        allowed = {"layer1", "layer23", "speaker", "whisper", "waveform"}
        if not self.weights or set(self.weights) - allowed:
            raise ValueError(f"Choose a nonempty subset of {sorted(allowed)}")
        if not all(math.isfinite(v) and v > 0 for v in self.weights.values()):
            raise ValueError("Set positive finite weights, omit disabled heads")
        if teacher.output_layer != 24:
            raise ValueError("Expected WavLM-Large L24 as the main teacher")
        self.layers = {f"layer{i}": i for i in (1, 23) if f"layer{i}" in self.weights}
        if self.layers:
            teacher.output_layer = [24, *self.layers.values()]
        self.dims = {k: teacher.cfg.encoder_embed_dim for k in self.layers}
        if "speaker" in self.weights:
            self.speaker = torch.jit.load(config.speaker_path, map_location="cpu")
            self.dims["speaker"] = 256
        if "whisper" in self.weights:
            self.whisper = WhisperFrames(config.whisper_path)
            self.dims["whisper"] = self.whisper.dim
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, clean):
        if clean.ndim == 3 and clean.size(1) == 1:
            clean = clean[:, 0]
        if clean.ndim != 2:
            raise ValueError("Expected mono clean waveforms [batch, samples]")
        feats = self.wavlm(clean, mask=False)
        out = {}
        if self.layers:
            feats, *extra = feats
            out.update(zip(self.layers, extra))
        if "speaker" in self.weights:
            out["speaker"] = self.speaker(speaker_fbank(clean))
        if "whisper" in self.weights:
            out["whisper"] = self.whisper(clean)
        if "waveform" in self.weights:
            out["waveform"] = clean.detach()
        return feats, out


class WaveDecoder(nn.Module):
    """BiLSTM followed by the inverse of the seven WavLM analysis strides."""
    def __init__(self, dim):
        super().__init__()
        self.rnn = nn.LSTM(dim, 128, bidirectional=True, batch_first=True)
        channels = [256, 128, 64, 32, 16, 8, 4, 1]
        layers = []
        for i, (kernel, stride) in enumerate([(2, 2)] * 2 + [(3, 2)] * 4 + [(10, 5)]):
            layers.append(nn.ConvTranspose1d(channels[i], channels[i+1], kernel, stride))
            if channels[i+1] != 1:
                layers.append(nn.GELU())
        self.decoder = nn.Sequential(*layers)
        # Default tiny kernels followed by six GELUs attenuate the signal at z.
        for layer in self.decoder:
            if isinstance(layer, nn.ConvTranspose1d):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="linear")
                nn.init.zeros_(layer.bias)

    def forward(self, z, length):
        x, _ = self.rnn(z)
        # WavLM_feat pads/crops to T*320 + 80. Never stretch the target in time.
        if length > x.size(1) * 320 + 80:
            x = F.pad(x.transpose(1, 2), (0, 1), mode="replicate").transpose(1, 2)
        return self.decoder(x.transpose(1, 2))[:, 0, :length]


class PredictionHeads(nn.Module):
    feature_version = "ln_mlp_cosine_v2"

    def __init__(self, dim, targets):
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
        self.wave = WaveDecoder(dim) if "waveform" in targets.weights else None

    def forward(self, z, length):
        out = {}
        for name, head in self.proj.items():
            x = z
            if name == "speaker":
                x = torch.cat((z.mean(1), z.std(1, unbiased=False)), dim=-1)
            out[name] = head(x)
        if self.wave is not None:
            out["waveform"] = self.wave(z, length)
        return out


def auxiliary_losses(predictions, targets):
    losses = {}
    for name, pred in predictions.items():
        target = targets[name]
        if name == "whisper" and target.size(1) != pred.size(1):
            target = F.interpolate(target.transpose(1, 2), size=pred.size(1),
                                   mode="linear", align_corners=False).transpose(1, 2)
        if pred.shape != target.shape:
            raise ValueError(f"{name}: {pred.shape} vs {target.shape}")
        if name == "waveform":
            losses[name] = F.l1_loss(pred, target)
        else:
            losses[name] = (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    return losses
