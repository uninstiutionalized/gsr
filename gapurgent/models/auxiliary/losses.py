"""Auxiliary losses before applying the configured task weights."""
from torch.nn import functional as F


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
