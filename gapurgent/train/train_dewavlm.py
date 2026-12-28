# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Adapted under Apache-2.0
# Source: https://github.com/cisco-open/pase/blob/main/train/train_wavlm.py

"""
Fine-tuning WavLM with denoising representation distillation (DRD) objective
"""
import os
import torch
import shutil
import random
import argparse
from omegaconf import OmegaConf
from models.auxiliary import CleanTargets, PredictionHeads, auxiliary_losses
import numpy as np
import torch.distributed as dist
import soundfile as sf
from datetime import datetime
from tqdm import tqdm
from glob import glob
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from utils.distributed_utils import reduce_value

from loaders.pipeline import Dataset
from models.wavlm.feature_extractor_plc import WavLM_feat
from models.vocoder.vocos.vocoder import VocosVocoder as WavLMDec
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR


seed = 34
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
# torch.backends.cudnn.deterministic =True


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


def run(rank, config, args):
    if args.world_size > 1:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12357'
        dist.init_process_group("nccl", rank=rank, world_size=args.world_size)
        torch.cuda.set_device(rank)
        dist.barrier()

    args.rank = rank
    args.device = torch.device("cpu" if args.device == "cpu" else f"cuda:{rank}")

    collate_fn = Dataset.collate_fn if hasattr(Dataset, "collate_fn") else None
    shuffle = False if args.world_size > 1 else True

    train_dataset = Dataset(**config['train_dataset'])
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset) if args.world_size > 1 else None
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                    sampler=train_sampler,
                                                    **config['train_dataloader'],
                                                    shuffle=shuffle,
                                                    collate_fn=collate_fn)

    validation_dataset = Dataset(**config['validation_dataset'])
    validation_sampler = torch.utils.data.distributed.DistributedSampler(validation_dataset) if args.world_size > 1 else None
    validation_dataloader = torch.utils.data.DataLoader(dataset=validation_dataset,
                                                        sampler=validation_sampler,
                                                        **config['validation_dataloader'],
                                                        shuffle=False,
                                                        collate_fn=collate_fn)

    vocoder = WavLMDec.from_pretrained(**config['vocoder_config']).to(args.device).eval() if config.get("vocoder_config") else None

    teacher = WavLM_feat(**config['teacher_config']).to(args.device).eval()
    model = WavLM_feat(**config['student_config']).to(args.device)

    heads = None
    gan = None
    if config.get("auxiliary") is not None:
        if config.samplerate != 16000 or model.output_layer != 24:
            raise ValueError("Auxiliary tasks require 16 kHz and L24 student features")
        # Persist the head layout in run metadata and checkpoints. Refuse
        # old 256-wide runs before writing any files in their directories.
        aux = config.auxiliary
        if "tasks" in aux:
            raise ValueError("Use the shared supervision configuration in holitok.yaml")
        if set(aux.weights) - {"waveform", "mel"} or "supervision" in aux:
            if aux.get("feature_version", PredictionHeads.feature_version) != PredictionHeads.feature_version:
                raise ValueError("Unsupported feature head version")
            aux.feature_version = PredictionHeads.feature_version
        # Preserve the sampling stream used by the original experiment.
        with torch.random.fork_rng(devices=[]):
            teacher = CleanTargets(teacher, config.auxiliary).to(args.device)
            heads = PredictionHeads(model.cfg.encoder_embed_dim, teacher, aux.get("supervision")).to(args.device)
            if aux.get("gan") is not None:
                from models.auxiliary.gan import WaveGAN
                if heads.wave is None:
                    raise ValueError("GAN requires an active waveform decoder")
                gan = WaveGAN(aux.gan, args.device, rank if args.world_size > 1 else None)

    if args.world_size > 1:
        if heads is not None:
            heads = torch.nn.parallel.DistributedDataParallel(
                heads, device_ids=[rank], find_unused_parameters=heads.supervision is not None)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    params = list(model.parameters())
    if heads is not None:
        params.extend(heads.parameters())
    optimizer = torch.optim.AdamW(params=params, lr=config['optimizer']['lr'], betas=(0.8, 0.99), weight_decay=0.01)
    scheduler = WarmupLR(optimizer, **config['scheduler'])

    loss = torch.nn.MSELoss()

    trainer = Trainer(config=config, model=[model, teacher, vocoder],
                      optimizer=optimizer, scheduler=scheduler, loss_func=loss,
                      train_dataloader=train_dataloader, validation_dataloader=validation_dataloader,
                      train_sampler=train_sampler, args=args, heads=heads, gan=gan)

    trainer.train()

    if args.world_size > 1:
        dist.destroy_process_group()


class Trainer:
    def __init__(self, config, model, optimizer, scheduler, loss_func,
                 train_dataloader, validation_dataloader, train_sampler, args, heads=None, gan=None):
        self.config = config
        self.heads = heads
        self.gan = gan
        self.aux = OmegaConf.to_container(config.auxiliary, resolve=True) if heads is not None else None
        self.model = model[0]
        self.teacher = model[1]
        self.vocoder = model[2]
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_func = loss_func

        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader

        self.train_sampler = train_sampler
        self.rank = args.rank
        self.device = args.device
        self.world_size = args.world_size

        self.default_fs = config['samplerate']

        # training config
        config['DDP']['world_size'] = args.world_size
        self.trainer_config = config['trainer']
        self.accum_steps = accumulation_steps(train_dataloader, self.world_size,
                                              self.trainer_config.get("global_batch_size"))
        if self.rank == 0:
            print(f"DeWavLM batch: {train_dataloader.batch_size} per rank x {self.world_size} ranks "
                  f"x {self.accum_steps} batches, {len(train_dataloader) // self.accum_steps} updates/epoch")
        self.epochs = self.trainer_config['epochs']
        self.save_checkpoint_interval = self.trainer_config['save_checkpoint_interval']
        self.clip_grad_norm_value = self.trainer_config['clip_grad_norm_value']
        self.resume = self.trainer_config['resume']

        if not self.resume:
            self.exp_path = self.trainer_config['exp_path'] + '_' + datetime.now().strftime("%Y-%m-%d-%Hh%Mm%Ss")

        else:
            self.exp_path = self.trainer_config['exp_path'] + '_' + self.trainer_config['resume_datetime']

        self.log_path = os.path.join(self.exp_path, 'logs')
        self.checkpoint_path = os.path.join(self.exp_path, 'checkpoints')
        self.sample_path = os.path.join(self.exp_path, 'val_samples')
        self.code_path = os.path.join(self.exp_path, 'codes')

        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.code_path, exist_ok=True)

        # Check compatibility before replacing any run metadata on resume.
        if self.resume:
            saved = Path(self.exp_path) / "config.yaml"
            if saved.exists() and OmegaConf.load(saved).get("auxiliary") != self.aux:
                raise ValueError("Resume requires matching auxiliary settings and head version. For older 256-wide heads use 3f5edfd.")

        # save the config
        if self.rank == 0:
            shutil.copy2(__file__, self.exp_path)
            if self.heads is None:
                shutil.copy2(args.config, Path(self.exp_path) / 'config.yaml')
            else:
                OmegaConf.save(config, Path(self.exp_path) / 'config.yaml', resolve=True)

            for file in Path(__file__).parent.parent.iterdir():
                if file.is_file():
                    shutil.copy2(file, self.code_path)
            for d in ['configs', 'loaders', 'models', 'utils', 'online_degrade_pairs']:
                shutil.copytree(Path(__file__).parent.parent / d, Path(self.code_path) / d, dirs_exist_ok=True)
            self.writer = SummaryWriter(self.log_path)

        self.start_epoch = 1
        self.best_score = 1e8


    def _set_train_mode(self):
        self.model.train()
        if self.heads is not None:
            self.heads.train()
        if self.gan is not None:
            self.gan.disc.train()

    def _set_eval_mode(self):
        self.model.eval()
        if self.heads is not None:
            self.heads.eval()
        if self.gan is not None:
            self.gan.disc.eval()

    def _head_module(self):
        return self.heads.module if self.world_size > 1 else self.heads

    def _objective(self, noisy_feat, clean, update_discriminator=False, info=None, second_feat=None):
        with torch.no_grad():
            if self.heads is None:
                target = self.teacher(clean, mask=False)
            else:
                target, extras = self.teacher(clean)
        loss = self.loss_func(noisy_feat, target)
        if second_feat is not None:
            loss = (loss + self.loss_func(second_feat, target)) / 2
        components = {"layer24": loss}
        if second_feat is not None:
            consistency = self.loss_func(noisy_feat, second_feat)
            components["noise_invariance"] = consistency
            loss = loss + self.config.noise_invariance_weight * consistency
        if self.heads is not None:
            preds = self.heads(noisy_feat, clean.shape[-1], info if info is not None else {})
            supervised = preds.pop("supervised", None)
            if supervised:
                loss = loss + self._head_module().supervision.weight * supervised["supervision"]
                components.update(supervised)
            terms = auxiliary_losses(preds, extras, self.teacher.weights)
            components.update(terms)
            loss = loss + sum(self.teacher.weights[k] * v for k, v in terms.items())
            if self.gan is not None:
                real, fake = extras["waveform"], preds["waveform"]
                if update_discriminator:
                    if self.accum_steps == 1:
                        d_loss = self.gan.update(real, fake, self.optimizer.param_groups[0]["lr"],
                                                 self.clip_grad_norm_value)
                    else:
                        # All generator microbatches must see the same discriminator.
                        d_loss = self.gan.accumulate(real, fake, self.accum_steps)
                adversarial, d_metric = self.gan.generator_terms(real, fake)
                components.update(adversarial)
                # D is optimized separately and must never enter G's total loss.
                components["discriminator"] = d_loss if update_discriminator else d_metric
                loss = loss + sum(self.gan.weights[k] * v for k, v in adversarial.items())
        return loss, components

    def _accumulate(self, sums, loss, components):
        metrics = dict(total=loss, **components)
        for task in ("asr", "er"):
            if task in metrics:
                metrics[task] = metrics[task].detach() * metrics[task + "_count"]
        values = torch.stack([v.detach() for v in metrics.values()])
        if self.world_size > 1:
            values = reduce_value(values)
        for k, v in zip(metrics, values.tolist()):
            if not np.isfinite(v):
                raise FloatingPointError(f"Non-finite {k} loss")
            sums[k] = sums.get(k, 0.) + v
        return sums["total"]

    def _log_components(self, split, sums, steps, epoch):
        if self.heads is not None or "noise_invariance" in sums:
            averages = {k: v / steps for k, v in sums.items()}
            # Metric reductions average ranks. Convert label counts to global
            # totals and report per-labeled-example task losses.
            for task in ("asr", "er"):
                key = task + "_count"
                if key in sums:
                    averages[key] = round(sums[key] * self.world_size)
                    if sums[key]:
                        averages[task] = sums[task] / sums[key]
                    else:
                        del averages[task]
                        print(f"{split} {epoch}: no {task} labels, supervision skipped")
            print(split, epoch, averages)
            for name, value in averages.items():
                self.writer.add_scalar(f"{split}/{name}", value, epoch)

    def _save_checkpoint(self, epoch, score):
        model_dict = self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict()
        state_dict = {'epoch': epoch,
                      'optimizer': self.optimizer.state_dict(),
                      'scheduler': self.scheduler.state_dict(),
                      'model': model_dict}

        if self.heads is not None:
            state_dict["heads"] = self._head_module().state_dict()
            state_dict["auxiliary"] = self.aux
        if self.gan is not None:
            state_dict["gan"] = self.gan.state_dict()
        if not np.isfinite(score):
            raise FloatingPointError(f"Non-finite validation score: {score}")
        improved = score < self.best_score
        self.best_score = min(self.best_score, score)
        state_dict["best_score"] = float(self.best_score)
        path = Path(self.checkpoint_path) / f"model_{epoch:03d}.tar"
        tmp = path.with_suffix(".tmp")
        torch.save(state_dict, tmp)
        tmp.replace(path)
        if improved:
            # A link keeps the exact best weights even after periodic pruning.
            best = path.with_name("best_model.tar")
            tmp.hardlink_to(path)
            tmp.replace(best)

    def _del_checkpoint(self, epoch, score):
        # Condition 1: epoch-1 is not a multiple of self.save_checkpoint_interval;
        # Condition 2: current score is best score.
        # if (epoch - 1) % self.save_checkpoint_interval != 0 or score == self.best_score:
        if (epoch - 1) % self.save_checkpoint_interval != 0:
            prev_epoch = epoch - 1
            checkpoint_file = os.path.join(self.checkpoint_path, f'model_{str(prev_epoch).zfill(3)}.tar')

            if os.path.exists(checkpoint_file):
                try:
                    os.remove(checkpoint_file)
                    print(f"Deleted checkpoint: {checkpoint_file}")
                except Exception as e:
                    print(f"Failed to delete checkpoint {checkpoint_file}: {e}")

    def _resume_checkpoint(self):
        latest_checkpoints = sorted(glob(os.path.join(self.checkpoint_path, 'model_*.tar')))[-1]

        map_location = self.device
        checkpoint = torch.load(latest_checkpoints, map_location=map_location)

        if checkpoint.get("auxiliary") != self.aux:
            raise ValueError("Resume requires matching auxiliary settings and head version. For older 256-wide heads use 3f5edfd.")
        if self.heads is not None:
            self._head_module().load_state_dict(checkpoint["heads"])
        if self.gan is not None:
            self.gan.load_state_dict(checkpoint["gan"])
        self.best_score = checkpoint.get('best_score', float('inf'))
        self.start_epoch = checkpoint['epoch'] + 1
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        if self.rank == 0:
            print(self.scheduler.state_dict())
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint['model'])


    def _train_epoch(self, epoch):
        sums = {}
        self.train_dataloader.dataset.sample_data_per_epoch()
        self.train_bar = tqdm(self.train_dataloader, ncols=120)
        self.optimizer.zero_grad(set_to_none=True)

        for step, (noisy, clean, info) in enumerate(self.train_bar, 1):
            noisy = noisy.to(self.device)     # (B, L)
            clean = clean.to(self.device)

            second_feat = None
            if isinstance(info, dict) and "second_view" in info:
                second = info.pop("second_view").to(self.device)
                # One DDP forward, with the original per-view PLC masking.
                noisy = torch.cat((noisy, second), dim=0)
                noisy_feat, second_feat = self.model(noisy, mask=True).chunk(2, dim=0)
            else:
                noisy_feat = self.model(noisy, mask=True)

            loss, components = self._objective(noisy_feat, clean, update_discriminator=True,
                                               info=info, second_feat=second_feat)
            total_loss = self._accumulate(sums, loss, components)

            (loss / self.accum_steps).backward()
            if step % self.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], self.clip_grad_norm_value,
                                               error_if_nonfinite=True)
                if self.gan is not None and self.accum_steps > 1:
                    self.gan.step(self.optimizer.param_groups[0]["lr"], self.clip_grad_norm_value)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            self.train_bar.desc = '   train[{}/{}][{}]'.format(
                epoch, self.epochs + self.start_epoch-1, datetime.now().strftime("%Y-%m-%d-%H:%M"))

            self.train_bar.postfix = 'train_loss={:.4f}'.format(total_loss / step)

        # 等待所有进程计算完毕
        if self.world_size > 1 and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        if self.rank == 0:
            self.writer.add_scalars('lr', {'lr': self.optimizer.param_groups[0]['lr']}, epoch)
            self.writer.add_scalars('train_loss', {'loss': total_loss / step}, epoch)
            self._log_components("train", sums, step, epoch)


    @torch.no_grad()
    def _validation_epoch(self, epoch):
        sums = {}
        self.validation_bar = tqdm(self.validation_dataloader, ncols=120)
        for step, (noisy, clean, info) in enumerate(self.validation_bar, 1):
            noisy = noisy.to(self.device)     # (B, L)
            clean = clean.to(self.device)

            noisy_feat = self.model(noisy, mask=True)
            loss, components = self._objective(noisy_feat, clean, info=info)
            total_loss = self._accumulate(sums, loss, components)

            if self.vocoder is not None and self.rank == 0 and (epoch<self.start_epoch + 10 or epoch %10 == 0) and step <= 10:
                clean_feat = self.model(clean, mask=False)

                noisy_recon = self.vocoder(noisy_feat.transpose(1,2))
                clean_recon = self.vocoder(clean_feat.transpose(1,2))

                uid = info['id'][0]
                noisy_gt_path = os.path.join(self.sample_path, '{}_noisy.wav'.format(uid))
                clean_gt_path = os.path.join(self.sample_path, '{}_clean.wav'.format(uid))
                noisy_recon_path = os.path.join(self.sample_path, '{}_enh_epoch{}.wav'.format(uid, str(epoch).zfill(3)))
                clean_recon_path = os.path.join(self.sample_path, '{}_ref_epoch{}.wav'.format(uid, str(epoch).zfill(3)))

                noisy_gt = noisy.cpu().squeeze().numpy()
                clean_gt = clean.cpu().squeeze().numpy()
                noisy_recon = noisy_recon.cpu().squeeze().numpy()
                clean_recon = clean_recon.cpu().squeeze().numpy()

                sf.write(noisy_gt_path, noisy_gt, self.default_fs)
                sf.write(clean_gt_path, clean_gt, self.default_fs)
                sf.write(noisy_recon_path, noisy_recon, self.default_fs)
                sf.write(clean_recon_path, clean_recon, self.default_fs)

            self.validation_bar.desc = 'validate[{}/{}][{}]'.format(
                epoch, self.epochs + self.start_epoch-1, datetime.now().strftime("%Y-%m-%d-%H:%M"))

            self.validation_bar.postfix = 'valid_loss={:.4f}'.format(total_loss / step)

        # 等待所有进程计算完毕
        if (self.world_size > 1) and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        if self.rank == 0:
            self.writer.add_scalars('val_loss', {'loss': total_loss / step}, epoch)
            self._log_components("val", sums, step, epoch)

        # Select checkpoints by the common primary target across ablations.
        return sums["layer24"] / step


    def train(self):
        if self.resume:
            self._resume_checkpoint()

        self._set_eval_mode()
        _ = self._validation_epoch(self.start_epoch - 1)

        for epoch in range(self.start_epoch, self.epochs + self.start_epoch):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            self._set_train_mode()
            self._train_epoch(epoch)

            self._set_eval_mode()
            valid_loss = self._validation_epoch(epoch)
            torch.cuda.empty_cache()

            if self.rank == 0:
                self._save_checkpoint(epoch, valid_loss)
                self._del_checkpoint(epoch, valid_loss)

        if self.rank == 0:
            print('------------Training for {} epochs has done!------------'.format(self.epochs))



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-C', '--config', default='configs/cfg_train_dewavlm.yaml')
    parser.add_argument('-D', '--device', default='0', help='The index of the available devices, e.g. 0,1,2,3')

    parser.add_argument('-A', '--aux', help='Optional clean-target YAML')
    parser.add_argument("--noise-invariance-weight", type=float,
                        help="Dream only: paired-view feature MSE weight (default 0)")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else args.device
    args.world_size = len(args.device.split(','))
    config = OmegaConf.load(args.config)
    weight = args.noise_invariance_weight
    if weight is None:
        weight = config.get("noise_invariance_weight", 0)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("noise_invariance_weight must be finite and nonnegative")
    if weight:
        if config.train_dataset.get("pipeline") != "dream" or config.train_dataset.mode != "train":
            raise ValueError("Noise invariance requires the Dream training pipeline")
        config.train_dataset.paired_views = True
        config.trainer.exp_path += f"_inv{weight}"
    config.noise_invariance_weight = weight
    if args.aux:
        config.auxiliary = OmegaConf.load(args.aux)
        config.trainer.exp_path += "_" + Path(args.aux).stem

    if args.world_size > 1:
        torch.multiprocessing.spawn(
            run, args=(config, args,), nprocs=args.world_size, join=True)
    else:
        run(0, config, args)
