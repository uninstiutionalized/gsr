"""Export the frozen WeSpeaker ResNet only, in the pyannote environment."""
import argparse
from pathlib import Path

import torch
from pyannote.audio import Model
from models.auxiliary import speaker_fbank


class Embedding(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model.resnet

    def forward(self, features):
        return self.net(features)[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = Model.from_pretrained(str(args.source)).cpu().eval()
    if model.hparams.fbank_centering_span is not None or model.hparams.dither:
        raise ValueError("Expected global centering and zero dither")
    torch.manual_seed(42)
    traced = torch.jit.trace(Embedding(model).eval(), torch.randn(1, 98, 80))
    for n, length in [(2, 16000), (1, 64000)]:
        wav = torch.randn(n, 1, length) * 0.05
        ref = model(wav)
        inputs = speaker_fbank(wav[:, 0])
        torch.testing.assert_close(inputs, model.compute_fbank(wav))
        actual = traced(inputs)
        assert actual.shape == (n, 256)
        torch.testing.assert_close(actual, ref)
        print("Verified", n, length, actual.shape)
    traced.save(str(args.output))


if __name__ == "__main__":
    main()
