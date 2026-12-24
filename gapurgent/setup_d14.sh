#!/usr/bin/env bash
# Rebuild the d14 overlay without modifying the existing Conda environments.
set -euo pipefail
cd "$(dirname "$0")"
base="${GAP_CONDA:-$HOME/miniconda3/envs}"
if [[ ! -x ../gap-env/bin/python ]]; then
    "$base/dream-gsr-train/bin/python" -m venv --without-pip --system-site-packages ../gap-env
fi
source ../gap-env/bin/activate
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for module in espnet espnet2 torch_complex typeguard humanfriendly resampy sox editdistance; do
    target="$base/dream-gsr-eval/lib/python3.10/site-packages/$module"
    if [[ -d "$target" && ! -e "$site/$module" ]]; then
        ln -s "$target" "$site/$module"
    fi
done
bash superb/setup_sox.sh
mkdir -p ../weights ../data ../runs ../logs
if [[ ! -e ../weights/WavLM-Large.pt ]]; then
    ln -s /hpc_stor03/sjtu_home/yiwei.guo/remote/code/dream-gsr/ckpts/WavLM-Large.pt ../weights/WavLM-Large.pt
fi
if [[ ! -e ../weights/gap ]]; then
    ln -s "$HOME/datasets/gap_urgenet_raw/local_prepared/gap_urgenet_trial/weights" ../weights/gap
fi
test -r ../weights/WavLM-Large.pt
test -r ../weights/gap/DeWavLM-Omni.pt
export LD_LIBRARY_PATH="${GAP_FFMPEG:-$base/longaudio_agent}/lib:${LD_LIBRARY_PATH:-}"
python -B -c 'import torch, torchaudio, resampy, pyarrow, train.train_dewavlm, train.train_predictor, train.train_postnet
from torio.utils.ffmpeg_utils import get_versions
print(torch.__version__, torch.cuda.is_available(), get_versions())'
