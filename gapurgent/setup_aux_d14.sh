#!/usr/bin/env bash
# Optional offline teachers for configs/aux/multi.yaml on d14.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../weights
base="${GAP_CONDA:-$HOME/miniconda3/envs}"
whisper="${WHISPER_CKPT:-/hpc_stor03/sjtu_home/yiwei.guo/remote/code/dream-gsr/ckpts/whisper/large-v3.pt}"
if [[ ! -e ../weights/whisper-large-v3.pt ]]; then
    test -r "$whisper" || { echo "Set WHISPER_CKPT to a local OpenAI Whisper file" >&2; exit 1; }
    ln -s "$whisper" ../weights/whisper-large-v3.pt
fi
if [[ ! -e ../weights/wespeaker_resnet34.ts ]]; then
    if [[ -z "${WESPEAKER_CKPT:-}" ]]; then
        shopt -s nullglob
        matches=("$HOME"/.cache/huggingface/hub/models--pyannote--speaker-diarization-community-1/snapshots/*/embedding/pytorch_model.bin)
        if (( ${#matches[@]} != 1 )); then
            echo "Set WESPEAKER_CKPT to a local pyannote WeSpeaker checkpoint" >&2
            exit 1
        fi
        WESPEAKER_CKPT="${matches[0]}"
    fi
    CUDA_VISIBLE_DEVICES='' "$base/longaudio_agent/bin/python" export_speaker.py \
        "$WESPEAKER_CKPT" ../weights/wespeaker_resnet34.ts
fi
test -r ../weights/whisper-large-v3.pt
../gap-env/bin/python -B -c 'import torch, whisper
torch.jit.load("../weights/wespeaker_resnet34.ts", map_location="cpu")
print("Local teachers ready")'
