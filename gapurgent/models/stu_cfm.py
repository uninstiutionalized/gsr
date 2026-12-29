"""StuPASE CFM conditioned on a frozen GSR encoder, independent of Cisco's data pipeline."""
from pathlib import Path
import sys
from zipfile import is_zipfile

import torch
from omegaconf import OmegaConf

from models.stu_source import SOURCE, check_source
from models.wavlm.feature_extractor_plc import WavLM_feat


def _upstream():
    check_source()
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from stupase.models.flow.cfm import CFM
    return CFM


def load_encoder(path, device):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    encoder = WavLM_feat(str(path), output_layer=24, frozen=True)
    if encoder.cfg.encoder_layers != 24 or encoder.cfg.encoder_embed_dim != 1024:
        raise ValueError("Expected a GSR WavLM-Large export with 24 layers and 1024 channels")
    return encoder.requires_grad_(False).eval().to(device)


def build_cfm(checkpoint=None, cfg=None):
    """Use only the upstream architecture. Both released and GSR checkpoints store cfg/model."""
    cls = _upstream()
    if checkpoint is not None:
        if cfg is not None:
            raise ValueError("A CFM checkpoint already specifies the architecture")
        # Avoid reading optimizer tensors when evaluating a full training checkpoint.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True,
                           mmap=is_zipfile(checkpoint))
        cfg = state["cfg"]
    elif cfg is None:
        source = SOURCE / "stupase/configs/cfg_train_flow.yaml"
        cfg = OmegaConf.load(source).cfm_config
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    model = cls(**cfg)
    if checkpoint is not None:
        model.load_state_dict(state["model"], strict=True)
    model.gsr_cfg = cfg
    return model


def _mono(wave):
    if wave.ndim == 3 and wave.size(1) == 1:
        wave = wave[:, 0]
    if wave.ndim != 2:
        raise ValueError("Expected mono audio [B,T] or [B,1,T]")
    return wave


@torch.no_grad()
def condition(encoder, noisy):
    # GSR normalizes each utterance independently, matching single-utterance StuPASE.
    return encoder(_mono(noisy), mask=False)


def flow_loss(cfm, encoder, noisy, clean):
    noisy, clean = _mono(noisy), _mono(clean)
    if noisy.shape != clean.shape:
        raise ValueError("Expected aligned noisy and clean audio")
    loss, _, _ = cfm(clean, noisy, condition(encoder, noisy))
    return loss


def load_vocoder(path, device):
    _upstream()
    from stupase.models.vocoder.vocos.vocoder import VocosVocoder
    state = torch.load(path, map_location="cpu", weights_only=True)
    vocoder = VocosVocoder(**state["cfg"])
    vocoder.load_state_dict(state["model"], strict=True)
    return vocoder.requires_grad_(False).eval().to(device)
