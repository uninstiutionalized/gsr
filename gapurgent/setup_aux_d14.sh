#!/usr/bin/env bash
# Offline preflight only. No weight downloads, symlinks, or checkpoint conversion.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
../gap-env/bin/python - "${1:-configs/aux/holitok.yaml}" <<'PY'
from pathlib import Path
from sys import argv
from omegaconf import OmegaConf

cfg = OmegaConf.load(argv[1])
required = [Path("../weights/WavLM-Large.pt")]
if "speaker" in cfg.weights:
    required.append(Path(cfg.speaker_path))
if "whisper" in cfg.weights:
    required.append(Path(cfg.whisper_path))
if "supervision" in cfg:
    folder = Path(cfg.supervision.qwen_path)
    required.extend(folder / name for name in (
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"))
missing = []
for path in required:
    ready = path.is_file() and path.stat().st_size > 0
    print("present" if ready else "missing", path)
    if not ready:
        missing.append(path)
if missing:
    raise SystemExit("Missing files. See AUXILIARY.md for model identifiers and paths.")
print("All expected files are present. Contents are checked on load.")
PY
