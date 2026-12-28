"""Paired URGENT signals and clean acoustic targets on the WavLM time grid."""
import csv
from functools import lru_cache
from pathlib import Path
import os

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from torchaudio.functional import resample


SR, WINDOW, HOP, BINS = 16000, 400, 320, 80
PITCH_WINDOW = 1024


def read_scp(path):
    records = {}
    with path.open(encoding="utf-8-sig") as fp:
        for i, line in enumerate(fp, 1):
            if not line.strip():
                continue
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2 or parts[0] in records or parts[1].endswith("|"):
                raise ValueError(f"{path}:{i}: expected unique ID and audio path (no pipes)")
            records[parts[0]] = parts[1]
    return records


def read_pairs(path, root=None, limit=None):
    path = Path(path)
    if path.is_dir():
        noisy, clean = read_scp(path / "wav.scp"), read_scp(path / "spk1.scp")
        if noisy.keys() != clean.keys():
            diff = sorted(noisy.keys() ^ clean.keys())
            raise ValueError(f"Mismatched SCP ids: {diff[:5]}")
        rows = [(uid, noisy[uid], clean[uid], "default") for uid in sorted(noisy)]
    else:
        with path.open(encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp, delimiter="\t")
            rows = [(r["id"], r["noisy"], r["clean"], r.get("condition") or "default")
                    for r in reader]
    if not rows:
        raise ValueError(f"No pairs in {path}")
    base = Path(root) if root else (path if path.is_dir() else path.parent)
    # Resolve the shared root once, avoiding per-file network stat calls.
    base = base.resolve()
    if limit is not None:
        rows = rows[:limit]
    pairs, seen = [], set()
    for uid, x, y, group in rows:
        if not uid or uid in seen or not x or not y:
            raise ValueError(f"Missing path or invalid/duplicate id {uid!r} in {path}")
        seen.add(uid)
        x, y = Path(os.path.normpath(base / x)), Path(os.path.normpath(base / y))
        if x == y:
            raise ValueError(f"{uid}: noisy input and clean target use the same file")
        pairs.append((uid, x, y, group))
    return pairs


def mono(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(samples.mean(axis=1))
    if not len(wave) or not torch.isfinite(wave).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return resample(wave, rate, SR) if rate != SR else wave


@lru_cache(maxsize=1)
def mel_bank():
    return torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=WINDOW, n_mels=BINS))


def log_mel(wave):
    spectrum = torch.stft(wave, WINDOW, HOP, window=torch.hann_window(WINDOW),
                          center=False, return_complex=True)
    return (mel_bank() @ spectrum.abs().square()).clamp_min(1e-10).log().T.contiguous()


def pitch(wave):
    # WavLM's first frame spans samples [0,400). Center each longer pYIN
    # analysis window on exactly that frame, with context padded at the edges.
    pad = (PITCH_WINDOW - WINDOW) // 2
    hz, voiced, confidence = librosa.pyin(
        np.pad(wave.numpy(), pad), sr=SR, fmin=55., fmax=600.,
        frame_length=PITCH_WINDOW, hop_length=HOP, center=False)
    voiced = voiced & np.isfinite(hz)
    # Predict octaves relative to 200 Hz. Unvoiced values never enter regression.
    octaves = np.log2(np.where(voiced, hz, 200.) / 200.)
    return torch.from_numpy(np.stack([octaves, voiced, confidence], axis=1).astype("float32"))


class Pairs(Dataset):
    def __init__(self, pairs, task, skip_invalid=False, gap=None):
        self.gap = gap
        self.skip_invalid = skip_invalid
        self.pairs, self.task = pairs, task

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        try:
            return self.load(index)
        except (ValueError, sf.LibsndfileError, OSError) as exc:
            if not self.skip_invalid:
                raise
            return self.pairs[index][0], str(exc), None, {}

    def load(self, index):
        uid, noisy_path, clean_path, condition = self.pairs[index]
        if self.gap is None:
            noisy, clean = mono(noisy_path), mono(clean_path)
        else:
            # Start from the reference only; never re-degrade the official noisy pair.
            view = index // (len(self.pairs) // 2) if self.gap.split == "train" else 0
            noisy, clean, condition = self.gap.render(clean_path, uid, view)
            uid = f"{uid}@{view}"
        if abs(len(noisy) - len(clean)) > 1:
            raise ValueError(f"{uid}: unaligned lengths after resampling: {len(noisy)}, {len(clean)}")
        n = min(len(noisy), len(clean))
        if n < WINDOW:
            raise ValueError(f"{uid}: fewer than {WINDOW} samples")
        # Keep all waveform samples. Only complete receptive fields have labels.
        if len(noisy) != len(clean):
            noisy = torch.nn.functional.pad(noisy, (0, len(clean) - n))
            clean = torch.nn.functional.pad(clean, (0, len(noisy) - len(clean)))
        if not noisy.any() or not clean.any():
            raise ValueError(f"{uid}: silent pair, check simulation or exclude explicitly")
        targets = {}
        if self.task in ("both", "f0"):
            targets["f0"] = pitch(clean)
        if self.task in ("both", "mel"):
            targets["mel"] = log_mel(clean)
            targets["input_mae"] = (log_mel(noisy) - targets["mel"]).abs().mean(1)
        return uid, condition, noisy, targets
