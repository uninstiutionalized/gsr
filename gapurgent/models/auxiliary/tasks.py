"""Label-dependent ASR and emotion supervision on noisy student frames."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def ids(value, device):
    x = torch.as_tensor(value, device=device)
    if x.is_floating_point() or x.dtype == torch.bool:
        raise ValueError("Expected integer labels or lengths")
    return x.long()


class ASRHead(nn.Module):
    """Independent per-frame token logits and CTC on transcribed examples."""
    def __init__(self, dim, vocab_size, blank_id=0):
        super().__init__()
        if not 0 <= blank_id < vocab_size or vocab_size < 2:
            raise ValueError("Invalid ASR vocabulary or blank_id")
        self.blank = blank_id
        self.vocab = vocab_size
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Linear(dim, vocab_size))

    def forward(self, z, lengths, info):
        if "asr_tokens" not in info and "asr_lengths" not in info:
            return z.new_zeros(()), 0
        if not {"asr_tokens", "asr_lengths"} <= info.keys():
            raise ValueError("Supply both asr_tokens and asr_lengths")
        tokens = ids(info["asr_tokens"], z.device)
        sizes = ids(info["asr_lengths"], z.device)
        if tokens.ndim != 2 or tokens.size(0) != len(z) or sizes.shape != lengths.shape:
            raise ValueError("Expected asr_tokens [B,U] and asr_lengths [B]")
        if ((sizes < 0) | (sizes > tokens.size(1))).any():
            raise ValueError("Invalid ASR target length")
        keep = sizes > 0
        if not keep.any():
            return z.new_zeros(()), 0
        tokens, sizes, frames = tokens[keep], sizes[keep], lengths[keep]
        valid = torch.arange(tokens.size(1), device=z.device)[None] < sizes[:, None]
        flat = tokens[valid]
        if ((flat < 0) | (flat >= self.vocab) | (flat == self.blank)).any():
            raise ValueError("Invalid token or CTC blank in ASR transcription")
        repeats = ((tokens[:, 1:] == tokens[:, :-1]) & valid[:, 1:]).sum(1)
        if (sizes + repeats > frames).any():
            raise ValueError("Too few valid student frames for the CTC target")
        logits = self.proj(z[keep]).float().log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(logits, flat, frames.cpu(), sizes.cpu(), blank=self.blank)
        return loss, len(sizes)


class EmotionHead(nn.Module):
    """Classify utterance-level emotion from masked mean and standard deviation."""
    def __init__(self, dim, num_classes):
        super().__init__()
        if num_classes < 2:
            raise ValueError("ER needs at least two classes")
        self.proj = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim),
                                  nn.GELU(), nn.Linear(dim, num_classes))

    def forward(self, z, lengths, info):
        if "emotion_id" not in info:
            return z.new_zeros(()), 0
        labels = ids(info["emotion_id"], z.device)
        if labels.shape != lengths.shape:
            raise ValueError("Expected emotion_id [B], use -100 when missing")
        keep = labels != -100
        if not keep.any():
            return z.new_zeros(()), 0
        x, n = z[keep], lengths[keep, None]
        mask = (torch.arange(z.size(1), device=z.device)[None] < n).unsqueeze(-1)
        mean = (x * mask).sum(1) / n
        var = ((x - mean[:, None]).square() * mask).sum(1) / n
        features = torch.cat([mean, (var + 1e-6).sqrt()], dim=-1)
        logits = self.proj(features)
        return F.cross_entropy(logits.float(), labels[keep]), len(x)


class SupervisedHeads(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        factories = {"asr": ASRHead, "er": EmotionHead}
        self.heads = nn.ModuleDict()
        self.weights = {}
        for name, options in config.items():
            if name not in factories:
                raise ValueError(f"Unknown supervised task: {name}")
            params = dict(options)
            weight = float(params.pop("weight"))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid {name} weight")
            self.weights[name] = weight
            self.heads[name] = factories[name](dim, **params)

    def forward(self, z, info):
        lengths = z.new_full((len(z),), z.size(1), dtype=torch.long)
        if "feature_lengths" in info:
            lengths = ids(info["feature_lengths"], z.device)
            if lengths.shape != (len(z),) or ((lengths < 1) | (lengths > z.size(1))).any():
                raise ValueError("feature_lengths must contain valid frame counts [B]")
        result = {}
        for name, head in self.heads.items():
            loss, count = head(z, lengths, info)
            result[name] = loss
            result[name + "_count"] = loss.new_tensor(float(count))
        return result
