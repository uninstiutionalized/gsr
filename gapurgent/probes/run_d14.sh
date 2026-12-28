#!/usr/bin/env bash
# From gapurgent. Use a new output directory for each run.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../gap-env/bin/activate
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
options=(--encoder "$weight" --layer "${LAYER:-24}" --device "$device" --task "${TASK:-both}")
if [[ "${PLC:-0}" == 1 ]]; then options+=(--plc); fi
train_opts=()
steps=()
case "$mode" in
    smoke) options+=(--limit 2 --workers 0); epochs=2 ;;
    quick) options+=(--workers "${WORKERS:-4}" --skip-invalid); epochs=1
           train_opts=(--hours 20); steps=(--max-steps 2000) ;;
    full) options+=(--workers "${WORKERS:-4}" --skip-invalid); epochs=${EPOCHS:-10} ;;
    *) echo "Expected smoke, quick or full" >&2; exit 2 ;;
esac
test -r "$weight"
for split in "$root/data/train_simulation" "$root/data/validation" "$test_root/data/non_blind"; do
    for scp in wav.scp spk1.scp; do
        [[ -r "$split/$scp" ]] || { echo "Missing $split/$scp" >&2; exit 1; }
    done
done
[[ ! -e "$out" ]] || { echo "Output already exists: $out" >&2; exit 1; }
mkdir -p "$out"
probe() { python -u -m probes.acoustic "$@"; }
probe extract "${options[@]}" "${train_opts[@]}" --pairs "$root/data/train_simulation" --root "$root" --out "$out/train"
probe extract "${options[@]}" --pairs "$root/data/validation" --root "$root" --out "$out/dev"
probe train --train "$out/train" --dev "$out/dev" --task "${TASK:-both}" --epochs "$epochs" "${steps[@]}" \
    --device "$device" --out "$out/run"
probe extract "${options[@]}" --pairs "$test_root/data/non_blind" --root "$test_root" --out "$out/test"
probe test --run "$out/run" --data "$out/test" --device "$device" --output "$out/results.json"
