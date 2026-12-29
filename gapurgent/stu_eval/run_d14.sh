#!/usr/bin/env bash
# Usage: bash stu_eval/run_d14.sh student.pt new_out [cpu|GPU] [smoke|quick] [cfm_checkpoint]
set -euo pipefail
cd "$(dirname "$0")/.."
source ../gap-env/bin/activate
export LD_LIBRARY_PATH="${GAP_FFMPEG:-$HOME/miniconda3/envs/longaudio_agent}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
encoder=${1:?exported GSR encoder .pt}
out=${2:?new experiment directory}
gpu=${3:-cpu}
mode=${4:-smoke}
args=()
if [[ -n "${5:-}" ]]; then args+=(--cfm "$5"); fi
case "$mode" in
    smoke) args+=(--smoke) ;;
    quick) ;;
    *) echo "Expected smoke or quick" >&2; exit 1 ;;
esac
if [[ "$gpu" != cpu ]]; then
    export CUDA_VISIBLE_DEVICES="$gpu"
    args+=(--device cuda:0)
fi
python -u -m stu_eval --encoder student "$encoder" --out "$out" "${args[@]}" \
    --dnsmos ../weights/dnsmos/sig_bak_ovr.onnx \
    --speaker ../weights/wespeaker_resnet34.ts --whisper ../weights/whisper-large-v3.pt
