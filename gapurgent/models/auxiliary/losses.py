"""Auxiliary losses before applying the configured task weights."""
from functools import lru_cache

from torch.nn import functional as F


@lru_cache(maxsize=1)
def _mel_loss():
    # The existing BigVGAN loss sums log-mel distances. Average over scales.
    from utils.loss_gan import MultiScaleMelSpectrogramLoss

    return MultiScaleMelSpectrogramLoss(
        sampling_rate=16000, window_lengths=[64, 128, 256, 512, 1024],
        n_mels=[10, 20, 40, 80, 128],
    )


def auxiliary_losses(predictions, targets, weights=None):
    losses = {}
    for name, pred in predictions.items():
        target = targets[name]
        if name == "whisper" and target.size(1) != pred.size(1):
            target = F.interpolate(target.transpose(1, 2), size=pred.size(1),
                                   mode="linear", align_corners=False).transpose(1, 2)
        if pred.shape != target.shape:
            raise ValueError(f"{name}: {pred.shape} vs {target.shape}")
        if name == "waveform":
            if weights is None or "waveform" in weights:
                losses[name] = F.l1_loss(pred, target)
            if weights is not None and "mel" in weights:
                criterion = _mel_loss()
                losses["mel"] = criterion(pred.float(), target.float()) / len(criterion.n_mels)
        else:
            losses[name] = (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    if weights is not None and set(losses) != set(weights):
        raise ValueError(f"Computed losses {list(losses)} do not match weights {list(weights)}")
    return losses
