"""Export the best distillation checkpoint for GAP's Encoder."""
import argparse
from pathlib import Path
import torch
from models.wavlm.feature_extractor_plc import WavLM_feat

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="../weights/WavLM-Large.pt")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    encoder = WavLM_feat(args.base, load_pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    encoder.load_state_dict(state["model"], strict=True)
    torch.save({"cfg": encoder.wavlm.cfg.__dict__, "model": encoder.wavlm.state_dict()}, args.output)
    WavLM_feat(args.output)
