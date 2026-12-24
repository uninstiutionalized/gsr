"""Measure the gradient of each weighted clean target at the student output."""
import argparse

import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from loaders.pipeline import Dataset
from models.auxiliary import CleanTargets, PredictionHeads, auxiliary_losses
from models.wavlm.feature_extractor_plc import WavLM_feat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-C", "--config", default="configs/d14_dewavlm.yaml")
    ap.add_argument("-A", "--aux", default="configs/aux/all_heads.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()
    torch.manual_seed(34)
    cfg = OmegaConf.load(args.config)
    ds = Dataset(**cfg.validation_dataset)
    teacher = WavLM_feat(**cfg.teacher_config)
    student = WavLM_feat(**cfg.student_config).to(args.device).eval()
    aux = OmegaConf.load(args.aux)
    teacher = CleanTargets(teacher, aux).to(args.device)
    heads = PredictionHeads(student.cfg.encoder_embed_dim, teacher).to(args.device)
    if aux.get("supervision") is not None:
        print("Feature/GAN gradients only. Test labeled Qwen supervision via tests/test_tasks.py.")
    weights = dict(teacher.weights)
    gan = None
    if aux.get("gan") is not None:
        from models.auxiliary.gan import WaveGAN
        gan = WaveGAN(aux.gan, args.device)
        gan.disc.eval()
        weights.update(gan.weights)
    for i in range(min(args.steps, len(ds))):
        noisy, clean, _ = ds[i]
        with torch.no_grad():
            z = student(noisy[None].to(args.device), mask=True)
            main_target, targets = teacher(clean[None].to(args.device))
        z.requires_grad_()
        pred = heads(z, clean.shape[-1])
        loss = F.mse_loss(z, main_target)
        base, = torch.autograd.grad(loss, z)
        if not torch.isfinite(base).all() or base.norm() == 0:
            raise ValueError("Invalid primary gradient, check noisy/clean pairing")
        print(f"sample={i} frames={z.size(1)} layer24={loss.item():.5f}")
        terms = auxiliary_losses(pred, targets, teacher.weights)
        if gan is not None:
            extra, _ = gan.generator_terms(targets["waveform"], pred["waveform"])
            terms.update(extra)
        for j, (name, value) in enumerate(terms.items(), 1):
            grad, = torch.autograd.grad(weights[name] * value, z, retain_graph=j < len(terms))
            if not torch.isfinite(grad).all() or grad.norm() == 0:
                raise ValueError(f"Invalid gradient for {name}")
            ratio = grad.norm() / base.norm()
            cosine = F.cosine_similarity(base.flatten(), grad.flatten(), dim=0)
            print(f"  {name:10s} loss={value.item():.5f} ratio={ratio.item():.6g} "
                  f"cos={cosine.item():+.4f}")


if __name__ == "__main__":
    main()
