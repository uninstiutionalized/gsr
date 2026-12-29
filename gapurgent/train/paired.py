"""Shared GSR training loaders and gradient accumulation for 16 kHz paired tasks."""
from torch.utils.data import DataLoader, DistributedSampler

from loaders.pipeline import Dataset


def paired_loaders(config, world_size):
    def loader(split):
        data = Dataset(**config[split + "_dataset"])
        sampler = DistributedSampler(data) if world_size > 1 else None
        stream = DataLoader(data, sampler=sampler, **config[split + "_dataloader"],
                            shuffle=split == "train" and sampler is None,
                            collate_fn=getattr(Dataset, "collate_fn", None))
        return stream, sampler

    train, sampler = loader("train")
    valid, _ = loader("validation")
    return train, valid, sampler


def accumulation_steps(loader, world_size, global_batch_size):
    """Count full per-rank batches in one synchronized optimizer update."""
    if global_batch_size is None:
        return 1
    batch = loader.batch_size * world_size
    steps, remainder = divmod(global_batch_size, batch)
    if remainder or steps < 1:
        raise ValueError(f"global_batch_size={global_batch_size} must be a positive multiple "
                         f"of batch_size * world_size ({batch})")
    if not loader.drop_last or not len(loader) or len(loader) % steps:
        raise ValueError("Use drop_last=true and a whole number of global batches per epoch")
    return steps
