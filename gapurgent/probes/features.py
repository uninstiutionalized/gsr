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
