"""Frozen teachers for clean frame and utterance targets."""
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
        allowed = {"layer1", "layer23", "speaker", "whisper", "waveform", "mel"}
        if not self.weights or set(self.weights) - allowed:
            raise ValueError(f"Choose a nonempty subset of {sorted(allowed)}")
        if not all(math.isfinite(v) and v > 0 for v in self.weights.values()):
            raise ValueError("Set positive finite weights, omit disabled heads")
        self.wave_decoder = getattr(config, "wave_decoder", None)
        # Unversioned HoliTok configs came from 512-channel checkpoints.
        self.upsample_initial_channel = getattr(config, "upsample_initial_channel", 512)
        if hasattr(config, "upsample_initial_channel") and self.wave_decoder != "holitok_16k":
            raise ValueError("upsample_initial_channel requires holitok_16k")
        if self.wave_decoder is not None:
            if self.wave_decoder not in ("holitok_16k", "bilstm"):
                raise ValueError("Unknown wave_decoder")
            if not {"waveform", "mel"}.intersection(self.weights):
                raise ValueError("A wave_decoder requires a waveform or mel weight")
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
        if {"waveform", "mel"}.intersection(self.weights):
            out["waveform"] = clean.detach()
        return feats, out
