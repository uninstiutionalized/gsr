"""Train only the StuPASE flow model on the existing GSR paired data recipes."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import os
from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.stu_cfm import build_cfm, flow_loss, load_encoder
from models.stu_source import COMMIT, digest
from train.paired import accumulation_steps, paired_loaders
from utils.distributed_utils import reduce_value
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR


def recipe(base, overlay):
    data, cfm = OmegaConf.load(base), OmegaConf.load(overlay)
    keys = ("train_dataset", "validation_dataset", "train_dataloader", "validation_dataloader",
            "optimizer", "scheduler", "trainer", "samplerate")
    cfg = OmegaConf.masked_copy(data, keys)
    # Keep CFM runs separate even when using the distillation recipe verbatim.
    base_path = Path(cfg.trainer.exp_path)
    cfg.trainer.exp_path = str(base_path.with_name("cfm" + base_path.name.removeprefix("dewavlm")))
    cfg.trainer.resume = False
    cfg = OmegaConf.merge(cfg, cfm.get("overrides", {}))
    cfg.encoder, cfg.init_cfm = cfm.encoder, cfm.get("init_cfm")
    cfg.source_commit = COMMIT
    # sample_data_per_epoch replaces dataset indices in the parent process.
    cfg.train_dataloader.persistent_workers = False
    if cfg.samplerate != 16000 or any(ds.default_fs != 16000 or ds.wav_len <= 0
                                      for ds in (cfg.train_dataset, cfg.validation_dataset)):
        raise ValueError("CFM training needs the GSR fixed-length 16 kHz paired recipes")
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epoch_loss(model, encoder, loader, device, epoch, rank, writer, *, opt=None,
               schedule=None, accumulation=1, clip=3.):
    training = opt is not None
    model.train(training)
    if not len(loader):
        raise ValueError("Empty CFM loader")
    if training:
        # The GSR datasets resample once per epoch, including after resume.
        # Legacy URGENT uses Python's global RNG to build the shared index.
        seed_all(34 + epoch)
        if hasattr(loader.dataset, "epoch"):
            loader.dataset.epoch = epoch
        loader.dataset.sample_data_per_epoch()
        opt.zero_grad(set_to_none=True)
    # Fixed validation masks, interpolation times, flow noise and condition dropout.
    seed_all(34 + rank + (epoch * 1000 if training else 0))
    total = torch.zeros((), device=device)
    update_sum = torch.zeros_like(total)
    for step, (noisy, clean, info) in enumerate(tqdm(loader, disable=rank != 0, desc="train" if training else "valid"), 1):
        if not torch.as_tensor(info["fs"]).eq(16000).all():
            raise ValueError("CFM only accepts 16 kHz pairs")
        update = training and step % accumulation == 0
        partial = training and not update and isinstance(model, DistributedDataParallel)
        with torch.set_grad_enabled(training), (model.no_sync() if partial else nullcontext()):
            loss = flow_loss(model, encoder, noisy.to(device), clean.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite flow matching loss")
            if training:
                (loss / accumulation).backward()
        total += loss.detach()
        if training:
            update_sum += loss.detach()
        if update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            opt.zero_grad(set_to_none=True)
            schedule.step()
            update_loss = reduce_value(update_sum / accumulation)
            update_sum.zero_()
            if writer:
                writer.add_scalar("train/lr", lr, schedule.last_epoch)
                writer.add_scalar("train/flow_loss", update_loss.item(), schedule.last_epoch)
    value = reduce_value(total / len(loader)).item()
    if writer:
        writer.add_scalar(("train" if training else "validation") + "/epoch_loss", value, epoch)
        writer.flush()
    return value


def run(rank, cfg, devices, out):
    world = len(devices.split(","))
    device = torch.device("cpu" if devices == "cpu" else f"cuda:{rank}")
    if world > 1:
        torch.cuda.set_device(rank)
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "12357")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    seed_all(34)
    train, valid, sampler = paired_loaders(cfg, world)
    tr = cfg.trainer
    accum = accumulation_steps(train, world, tr.get("global_batch_size"))
    ckpts = out / "checkpoints"
    encoder = load_encoder(cfg.encoder, device)
    resume = None
    if tr.resume:
        last = max(ckpts.glob("model_*.tar"), key=lambda p: int(p.stem.split("_")[-1]))
        resume = torch.load(last, map_location="cpu", weights_only=True)
        if resume["encoder_sha256"] != cfg.encoder_sha256:
            raise ValueError("Resume requires the same frozen GSR encoder")
        net = build_cfm(cfg=resume["cfg"])
        net.load_state_dict(resume["model"], strict=True)
    else:
        net = build_cfm(cfg.init_cfm)
    net.to(device)
    model = DistributedDataParallel(net, device_ids=[rank]) if world > 1 else net
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.optimizer.lr, betas=(.8, .99), weight_decay=.01)
    schedule = WarmupLR(opt, **cfg.scheduler)
    start, best = 1, float("inf")
    if resume is not None:
        opt.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["scheduler"])
        start, best = resume["epoch"] + 1, resume["best_score"]
        del resume
    writer = None
    if rank == 0:
        ckpts.mkdir(parents=True, exist_ok=tr.resume)
        OmegaConf.save(cfg, out / f"config{'' if start == 1 else '_resume_' + str(start)}.yaml", resolve=True)
        writer = SummaryWriter(str(out / "logs"))
        print(f"CFM only: {out}, frozen encoder {cfg.encoder}, {len(train) // accum} updates/epoch")
    try:
        for epoch in range(start, start + tr.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            loss = epoch_loss(model, encoder, train, device, epoch, rank, writer, opt=opt,
                              schedule=schedule, accumulation=accum, clip=tr.clip_grad_norm_value)
            score = epoch_loss(model, encoder, valid, device, epoch, rank, writer)
            if rank == 0:
                print(f"epoch {epoch}: train={loss:.6f} validation={score:.6f}")
                path = ckpts / f"model_{epoch:03d}.tar"
                tmp = path.with_suffix(".tmp")
                improved = score < best
                best = min(best, score)
                torch.save(dict(epoch=epoch, model=net.state_dict(), cfg=net.gsr_cfg,
                                optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                                best_score=best, encoder_sha256=cfg.encoder_sha256), tmp)
                tmp.replace(path)
                if improved:
                    tmp.hardlink_to(path)
                    tmp.replace(ckpts / "best_model.tar")
                if (epoch - 1) % tr.save_checkpoint_interval:
                    (ckpts / f"model_{epoch-1:03d}.tar").unlink(missing_ok=True)
            if world > 1:
                dist.barrier()
    finally:
        if writer:
            writer.close()
        if world > 1:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-C", "--config", required=True, help="Existing GSR paired data recipe")
    parser.add_argument("-F", "--flow", default="configs/stu_cfm.yaml")
    parser.add_argument("-D", "--device", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else args.device
    cfg = recipe(args.config, args.flow)
    cfg.encoder_sha256 = digest(cfg.encoder)
    cfg.world_size = len(args.device.split(","))
    tr = cfg.trainer
    suffix = tr.resume_datetime if tr.resume else datetime.now().strftime("%Y-%m-%d-%Hh%Mm%Ss")
    out = Path(f"{tr.exp_path}_{suffix}")
    if cfg.world_size > 1:
        torch.multiprocessing.spawn(run, args=(cfg, args.device, out), nprocs=cfg.world_size)
    else:
        run(0, cfg, args.device, out)


if __name__ == "__main__":
    main()
