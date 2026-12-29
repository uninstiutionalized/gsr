"""Frozen WavLM layer selection and task-specific S3PRL-style scalar mixing."""
import argparse
import os

import torch
from torch import nn

from models.wavlm.feature_extractor_plc import WavLM_feat
from .protocol import CONFIG


def parse_layer(value):
    value = str(value).lower()
    if value in {"weighted", "all"}:
        return "weighted"
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("Use a nonnegative layer index or weighted")
    return int(value)


def add_layer_option(parser):
    parser.add_argument("--layer", type=parse_layer,
                        default=os.environ.get("LAYER") or str(CONFIG["layer"]),
                        help="0 = input to block 1, 1..N = block output, weighted = learn over 0..N")


def load_encoder(path, layer, device):
    # WavLM_feat accepts a list of indices and returns the same raw
    # features as individual layer calls, in one frozen forward pass.
    model = WavLM_feat(path, output_layer=layer, frozen=True)
    depth = model.cfg.encoder_layers
    if layer == "weighted":
        model.output_layer = list(range(depth + 1))
    elif not 0 <= layer <= depth:
        raise ValueError(f"Layer {layer} outside encoder range 0..{depth}")
    return model.eval().to(device)


def feature_spec(model):
    layers = model.output_layer
    spec = dict(dim=model.cfg.encoder_embed_dim, feature_norm="none")
    if isinstance(layers, list):
        spec.update(layer="weighted", layers=layers)
    else:
        spec.update(layer=layers)
    return spec


@torch.no_grad()
def features(model, waveform, mask=False, pool=False):
    """One utterance. Time stays first so the existing segmentation is unchanged."""
    output = model(waveform[None], mask=mask, normalize_output=False)
    if isinstance(output, list):
        # Time averaging commutes with a global scalar mixture (SID and ER).
        return torch.stack([z[0].mean(0) if pool else z[0] for z in output], dim=-2)
    return output[0].mean(0) if pool else output[0]


def encoder_precision(device):
    device = torch.device(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return "bf16"
    return "fp32"


def extraction_info(online, device):
    return dict(train_extraction="online" if online else "offline",
                train_encoder_dtype=encoder_precision(device) if online else "fp32")


def _length_groups(waves):
    # Bound padded work even if a duration batch contains one very long tail.
    group = []
    for i in sorted(range(len(waves)), key=lambda j: waves[j].numel()):
        if group and waves[i].numel() > 2 * waves[group[0]].numel():
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def _encode_group(model, waves, device, pool):
    wavlm = model.wavlm
    padded = [model.pad(w[None])[0] for w in waves]
    # WavLM_feat.pad aligns each waveform to 320 * frames + 80 samples.
    lengths = [w.numel() // 320 for w in padded]
    if min(lengths) < 1:
        raise ValueError("WavLM requires at least one complete frame")
    if model.cfg.extractor_mode == "default":
        # The first convolution uses group norm across time. Extra waveform
        # padding would change all valid features, even after attention masking.
        conv = [wavlm.feature_extractor(w[None].to(device))[0].T for w in padded]
        x = nn.utils.rnn.pad_sequence(conv, batch_first=True)
    else:
        audio = nn.utils.rnn.pad_sequence(padded, batch_first=True).to(device)
        x = wavlm.feature_extractor(audio).transpose(1, 2)
    if x.size(1) != max(lengths):
        raise ValueError("Unexpected WavLM frame stride")
    x = wavlm.layer_norm(x)
    if wavlm.post_extract_proj is not None:
        x = wavlm.post_extract_proj(x)
    x = wavlm.dropout_input(x)
    frame = torch.arange(x.size(1), device=device)
    mask = frame[None, :] >= torch.tensor(lengths, device=device)[:, None]
    layers = model.output_layer
    multiple = isinstance(layers, list)
    indices = layers if multiple else [layers]
    _, states = wavlm.encoder(x, padding_mask=mask, layer=max(indices) - 1)
    for i, length in enumerate(lengths):
        # Encoder states are [time, batch, channel]. Trim before reducing.
        valid = [states[k][0][:length, i].float() for k in indices]
        if pool:
            valid = [z.mean(0) for z in valid]
        yield torch.stack(valid, dim=-2) if multiple else valid[0]


@torch.no_grad()
def batch_features(model, waves, pool=False):
    """Frozen raw layers per utterance, on the encoder device, with PLC disabled."""
    device = next(model.parameters()).device
    result = [None] * len(waves)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=encoder_precision(device) == "bf16"):
        for group in _length_groups(waves):
            encoded = _encode_group(model, [waves[i] for i in group], device, pool)
            for i, z in zip(group, encoded):
                result[i] = z
    return result


class WeightedHead(nn.Module):
    def __init__(self, layers, dim, outputs):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(layers))
        self.linear = nn.Linear(dim, outputs)

    def forward(self, z):
        if z.ndim < 3 or z.size(-2) != self.logits.numel():
            raise ValueError("Expected (..., layers, dim) features with a batch/time axis")
        mixed = torch.matmul(self.logits.softmax(0), z)
        return self.linear(mixed)


def make_head(spec, outputs):
    if spec["layer"] == "weighted":
        return WeightedHead(len(spec["layers"]), spec["dim"], outputs)
    # Preserve the state_dict layout of existing single-layer checkpoints.
    return nn.Linear(spec["dim"], outputs)


def layer_weights(heads):
    return {name: head.logits.detach().softmax(0).cpu().tolist()
            for name, head in heads.items() if isinstance(head, WeightedHead)}
