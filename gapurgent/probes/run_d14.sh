#!/usr/bin/env bash
# From gapurgent. Use a new output directory for each run.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../gap-env/bin/activate
export LD_LIBRARY_PATH="${GAP_FFMPEG:-$HOME/miniconda3/envs/longaudio_agent}/lib:${LD_LIBRARY_PATH:-}"
gap=(--snr "${SNR_MIN:--5}" "${SNR_MAX:-15}" --seed "${GAP_SEED:-34}")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
weight=${1:?specify an exported encoder .pt}
out=${2:?specify an output directory}
gpu=${3:-cpu}
mode=${4:-smoke}
device=cpu
if [[ "$gpu" != cpu ]]; then
    export CUDA_VISIBLE_DEVICES="$gpu"
    device=cuda:0
fi
base=${DATASETS:-/hpc_stor03/sjtu_home/yiwei.guo/datasets}
root=${URGENT_TRAIN:-$base/urgent26_track1_universal_se/urgent26_track2_se_dataset}
test_root=${URGENT_TEST:-$base/urgent2026_test/track1/nonblind_with_label}
options=(--encoder "$weight" --device "$device" --task "${TASK:-both}")
if [[ "${PLC:-0}" == 1 ]]; then options+=(--plc); fi
train_opts=(--protocol-train --pairs splits/clean500.txt)
epochs=1
workers=${WORKERS:-4}
case "$mode" in
    smoke) workers=${WORKERS:-0}; options+=(--limit 2); train_steps=(--max-steps 2) ;;
    quick) train_steps=(--fixed-budget) ;;
    full) options+=(--skip-invalid); epochs=${EPOCHS:-10}
          train_opts=("${gap[@]}" --gap-split train --pairs "$root/data/train_simulation" --root "$root"); train_steps=() ;;
    *) echo "Expected smoke, quick or full" >&2; exit 2 ;;
esac
options+=(--workers "$workers")
test -r "$weight"
for scp in wav.scp spk1.scp; do
    test -r "$test_root/data/non_blind/$scp" || { echo "Missing test $scp" >&2; exit 1; }
done
[[ ! -e "$out" ]] || { echo "Output already exists: $out" >&2; exit 1; }
mkdir -p "$out"
probe() { python -u -m probes.acoustic "$@"; }
probe extract "${options[@]}" "${train_opts[@]}" --out "$out/train"
# Evaluation must not silently discard any of the official pairs.
test_options=()
for opt in "${options[@]}"; do
    if [[ "$opt" != --skip-invalid ]]; then test_options+=("$opt"); fi
done
probe extract "${test_options[@]}" --pairs "$test_root/data/non_blind" --root "$test_root" --out "$out/test"
probe train "${train_steps[@]}" --train "$out/train" --monitor-test "$out/test" --task "${TASK:-both}" --epochs "$epochs" \
    --device "$device" --workers "$workers" --out "$out/run"
mv "$out/run/results.json" "$out/results.json"
