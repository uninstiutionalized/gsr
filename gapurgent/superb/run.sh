#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(realpath "$here/../..")
source "$base/gap-env/bin/activate"
export PYTHONPATH="$base/reference/s3prl"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/sox/usr/lib/x86_64-linux-gnu:$HOME/miniconda3/envs/longaudio_agent/lib:${LD_LIBRARY_PATH:-}"
export PATH="$VIRTUAL_ENV/sox/usr/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
task=${1:-check}
case "$task" in
  check) cd "$PYTHONPATH/s3prl"; exec python -u "$here/smoke.py" ;;
  pr) recipe=ctc ;;
  sid) recipe=voxceleb1 ;;
  asv|asv_cleaned) recipe=sv_voxceleb1 ;;
  er[1-5]) recipe=emotion ;;
  *) echo "Tasks: check pr sid asv asv_cleaned er1 .. er5"; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=${2:-0}
weight=$(realpath "${3:-$base/weights/gap/DeWavLM-Omni.pt}")
test -r "$weight"
run="${task}_$(basename "$weight" .pt)_$(date +%Y%m%d_%H%M%S)"
cfg="$here/$task.yaml"
if [[ "${4:-}" == smoke ]]; then
    run="smoke_$run"
    tmp="$base/runs/superb/$run/smoke"
    mkdir -p "$tmp"
    python "$here/short_config.py" "$cfg" "$tmp/config.yaml"
    cfg="$tmp/config.yaml"
    if [[ $recipe == sv_voxceleb1 ]]; then
        # Keep the VAD length cache for the small subset away from full runs.
        src="$PYTHONPATH/s3prl"
        mkdir -p "$tmp/s3prl/downstream/sv_voxceleb1"
        for item in "$src"/*; do
            [[ ${item##*/} == downstream ]] || ln -s "$item" "$tmp/s3prl/"
        done
        for item in "$src/downstream"/*; do
            [[ ${item##*/} == sv_voxceleb1 ]] || ln -s "$item" "$tmp/s3prl/downstream/"
        done
        cp "$src"/downstream/sv_voxceleb1/*.py "$tmp/s3prl/downstream/sv_voxceleb1/"
        export PYTHONPATH="$tmp:$PYTHONPATH"
    fi
fi
cd "$base/reference/s3prl/s3prl"
exec python -u run_downstream.py -m train -n "$run" -p "$base/runs/superb/$run" \
    -d "$recipe" -c "$cfg" -u wavlm_local -k "$weight"
