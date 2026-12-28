#!/usr/bin/env bash
# Run the five frozen L24 probes. No training jobs are submitted.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../gap-env/bin/activate
export LD_LIBRARY_PATH="${GAP_FFMPEG:-$HOME/miniconda3/envs/longaudio_agent}/lib:${LD_LIBRARY_PATH:-}"
gap=(--snr "${SNR_MIN:--5}" "${SNR_MAX:-15}" --seed "${GAP_SEED:-34}")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
budget=(--batch-config "${BATCH_CONFIG:-configs/d14_urgent_utterance.yaml}")
if [[ -n "${BATCH_SECONDS:-}" ]]; then budget+=(--batch-seconds "$BATCH_SECONDS"); fi
weight=${1:?exported encoder .pt}
out=${2:?new output directory}
gpu=${3:-cpu}
mode=${4:-smoke}
args=()
case "$mode" in
    smoke) args+=(--smoke) ;;
    quick) ;;
    *) echo "Expected smoke or quick" >&2; exit 2 ;;
esac
if [[ "$gpu" != cpu ]]; then
    export CUDA_VISIBLE_DEVICES="$gpu"
    args+=(--device cuda:0)
fi
test -r "$weight"
mkdir "$out"
LAYER=24 PLC=0 TASK=both bash probes/run_d14.sh "$weight" "$out/acoustic" "$gpu" "$mode"
python -u -m probes.understanding "$weight" "$out" "${budget[@]}" "${args[@]}" "${gap[@]}"
