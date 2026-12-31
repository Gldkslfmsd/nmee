#!/bin/bash
# Install DOA (simulstream) with a model, and download the model from HuggingFace.
#
#   ./install.sh                # Phi-4-Multimodal into .venv-phi4, 11 GB model
#   ./install.sh qwen3-omni     # Qwen3-Omni into .venv-qwen3-omni, 70 GB model. Not tested yet
#
#   PYTHON=...       python for the venv, default: python3.12
#   CUDA=...         default: cu128, it is required on the UFAL cluster
#   NO_DOWNLOAD=1    don't download the model now, but in the first job
#
# The model goes to the HuggingFace cache, set HF_HOME if it should be elsewhere than in ~/.cache.
# It can be run again after an interruption. No GPU is needed.

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

simulstream=b9952dd  # version 1.0.0
model=${1:-phi4}
case "$model" in
    phi4)
        hf=microsoft/Phi-4-multimodal-instruct
        torch="torch==2.7.1 torchvision==0.22.1"
        packages="numpy<2.3 transformers==4.48.2 peft==0.13.2 accelerate==1.3.0 backoff soundfile scipy pillow"
        module=phi4multimodal_doa ;;
    qwen3-omni)
        hf=Qwen/Qwen3-Omni-30B-A3B-Instruct
        torch="torch torchvision"
        packages="transformers==5.1.0 accelerate qwen-omni-utils audioread soundfile"  # 5.0.0 can't load Qwen3-Omni; audioread is needed by qwen-omni-utils, but it does not install it
        module=qwenomni_doa ;;
    *) echo "usage: ./install.sh [phi4|qwen3-omni]" >&2; exit 1 ;;
esac
venv=.venv-$model

echo "== simulstream"
[ -d simulstream/.git ] || git clone https://github.com/hlt-mt/simulstream.git
git -C simulstream checkout -q $simulstream

echo "== $venv"
[ -x $venv/bin/pip ] || "${PYTHON:-python3.12}" -m venv $venv
$venv/bin/pip install $torch --index-url "https://download.pytorch.org/whl/${CUDA:-cu128}"
$venv/bin/pip install $packages ./simulstream

echo "== check"
$venv/bin/python -c "
import torch, transformers
import simulstream.server.speech_processors.$module
print('torch', torch.__version__, '| transformers', transformers.__version__, '| GPU here:', torch.cuda.is_available())"

if [ -z "$NO_DOWNLOAD" ]; then
    echo "== download $hf"
    $venv/bin/python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$hf'))"
fi
echo "== $model is installed"
