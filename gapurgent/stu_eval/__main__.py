"""Compare exported GSR encoders on the same URGENT audio with a fixed CFM and Mel vocoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import soundfile as sf
import torch

from models.stu_source import COMMIT, ROOT, digest
from probes.cache import write_json
from probes.pairs import mono, read_pairs, read_scp
from probes.protocol import SEED, TASKS
from .assets import HASHES, REVISION, WEIGHTS
from .backend import Backend, seed_for
from .metrics import Scorer, compare, markdown

DEFAULT_BASELINE = ROOT / "weights/gap/DeWavLM-Omni.pt"


def inputs(root, smoke=False):
    scp = root / "data/non_blind"
    pairs = read_pairs(scp, root)
    labels = read_scp(scp / "text")
    langs = read_scp(scp / "utt2lang")
    ids = {uid for uid, *_ in pairs}
    if ids != labels.keys() or ids != langs.keys() or len(ids) != TASKS["acoustic"]["test"]:
        raise ValueError("Incomplete URGENT non_blind split, transcripts or languages")
    if smoke:
        pairs = [next(p for p in pairs if langs[p[0]] == lang) for lang in ("eng", "zho")]
    return [(uid, x, y, langs[uid], labels[uid]) for uid, x, y, _ in pairs]


def audio_pair(x, y):
    noisy, clean = mono(x), mono(y)
    if abs(len(noisy) - len(clean)) > 1:
        raise ValueError(f"Unaligned URGENT pair: {x}, {y}")
    if not noisy.any() or not clean.any():
        raise ValueError(f"Silent URGENT pair: {x}, {y}")
    n = max(len(noisy), len(clean))
    return tuple(torch.nn.functional.pad(wav, (0, n - len(wav))) for wav in (noisy, clean))


def checkpoint(path):
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(path)
    return resolved


def describe(path):
    return dict(name=path.name, path=str(path.resolve()), sha256=digest(path))


def describe_backend(path, release_name):
    info = describe(path)
    if info["sha256"] == HASHES[release_name]:
        info["hf_revision"] = REVISION
    return info


def candidates(items):
    selected = {}
    for name, path in items:
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or name in {"noisy", "baseline"} or name in selected):
            raise ValueError(f"Duplicate, reserved or invalid encoder name: {name}")
        selected[name] = checkpoint(path)
    return selected


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Use a new experiment directory: {args.out}")
    variants = candidates(args.encoder)
    baseline = checkpoint(args.baseline)
    baseline_name = "omni" if baseline == DEFAULT_BASELINE.resolve() else args.baseline.stem
    cfm = checkpoint(args.cfm or args.weights / "CFM.pt")
    vocoder = checkpoint(args.vocoder or args.weights / "Vocoder_Mel-16k.pt")
    files = {"baseline": baseline, **variants}
    records = inputs(args.test_root, args.smoke)
    backend = Backend(baseline, cfm, vocoder, args.device)
    scorer = Scorer(args.device, args.dnsmos, args.speaker, args.whisper)
    paths = {name: path for name, path in vars(args).items()
             if name in ("dnsmos", "speaker", "whisper") and path}
    config = dict(seed=args.seed, device=args.device, sample_rate=16000, smoke=args.smoke,
                  gsr_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                     text=True).strip(),
                  cisco_commit=COMMIT, baseline_name=baseline_name,
                  backend=dict(cfm=describe_backend(cfm, "CFM.pt"),
                               vocoder=describe_backend(vocoder, "Vocoder_Mel-16k.pt")),
                  layer=24, steps=8, cfg_strength=.5, sway_sampling_coef=-1.,
                  test_root=str(args.test_root.resolve()), count=len(records),
                  encoders={k: describe(p) for k, p in files.items()},
                  scorers={k: describe(p) for k, p in paths.items()})
    args.out.mkdir(parents=True)
    write_json(args.out / "config.json", config)
    arms = {}
    for name in ("noisy", *files):
        if name in variants:
            backend.replace_encoder(files[name])
        folder = args.out / name
        folder.mkdir()
        rows = arms[name] = []
        print(f"{name}: {files.get(name, 'unprocessed input')}", flush=True)
        with (folder / "utterances.jsonl").open("w", encoding="utf-8") as log:
            for i, (uid, x, y, lang, text) in enumerate(records):
                noisy, clean = audio_pair(x, y)
                seed = seed_for(uid, args.seed)
                wave = noisy if name == "noisy" else backend.enhance(noisy, seed)
                scores = scorer.score(wave, clean, lang, text, uid)
                row = dict(uid=uid, language=lang, seed=seed, samples=len(wave),
                           input_sha256=hashlib.sha256(noisy.numpy().tobytes()).hexdigest(),
                           reference_sha256=hashlib.sha256(clean.numpy().tobytes()).hexdigest(), **scores)
                if name != "noisy":
                    row["file"] = f"{i:05d}.wav"
                    sf.write(folder / row["file"], wave.numpy(), 16000, subtype="FLOAT")
                print(json.dumps(row, allow_nan=False), file=log)
                rows.append(row)
                if (i + 1) % 50 == 0:
                    log.flush()
                    print(name, i + 1, "/", len(records), flush=True)
    report = compare(arms)
    report["baseline_name"] = baseline_name
    report["by_language"] = {
        lang: compare({k: [row for row in rows if row["language"] == lang] for k, rows in arms.items()})
        for lang in sorted({r[3] for r in records})
    }
    (args.out / "results.md").write_text(markdown(report, args.smoke), encoding="utf-8")
    write_json(args.out / "results.json", report)
    print(json.dumps(report["delta_vs_baseline"], indent=2, allow_nan=False))


def main(argv=None):
    root = Path(os.environ.get("DATASETS", "/hpc_stor03/sjtu_home/yiwei.guo/datasets"))
    test = os.environ.get("URGENT_TEST", root / "urgent2026_test/track1/nonblind_with_label")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", nargs=2, action="append", metavar=("NAME", "EXPORTED_PT"), required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="Reference encoder (default: DeWavLM-Omni)")
    parser.add_argument("--weights", type=Path, default=WEIGHTS,
                        help="Directory containing default CFM and vocoder files")
    parser.add_argument("--cfm", type=Path, help="CFM .pt or GSR CFM training checkpoint")
    parser.add_argument("--vocoder", type=Path, help="Mel vocoder .pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, default=Path(test))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke", action="store_true", help="One English and one Mandarin utterance")
    parser.add_argument("--dnsmos", type=Path, help="DNSMOS non-personalized sig_bak_ovr.onnx")
    parser.add_argument("--speaker", type=Path, help="WeSpeaker ResNet34 TorchScript checkpoint")
    parser.add_argument("--whisper", type=Path, help="Whisper large-v3 for WER and Chinese CER")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
