#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../gap-env/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
ff="${GAP_FFMPEG:-$HOME/miniconda3/envs/longaudio_agent}"
export LD_LIBRARY_PATH="$ff/lib:${LD_LIBRARY_PATH:-}"
stage=${1:-dewavlm}
mode=${2:-smoke}
case "$stage" in dewavlm|postnet|predictor) ;; *) exit 2;; esac
case "$mode" in
    smoke|urgent) cfg="configs/d14_${stage}_$mode.yaml" ;;
    train) cfg="configs/d14_$stage.yaml" ;;
    train-urgent) cfg="configs/d14_${stage}_full_urgent.yaml" ;;
    *.yaml) cfg="$mode" ;;
    *) exit 2 ;;
esac
devices=${3:-0}
if [[ "$stage" == dewavlm && ( "$mode" == train || "$mode" == train-urgent ) ]]; then
    devices=${3:-0,1}
fi
extra=()
if [[ -n "${4:-}" ]]; then
    [[ "$stage" == dewavlm ]] || { echo "Aux heads require dewavlm" >&2; exit 2; }
    extra=(-A "$4")
fi
exec python -u -m "train.train_$stage" -C "$cfg" -D "$devices" "${extra[@]}"
