#!/bin/bash
# Install vLLM into .venv and download the models from HuggingFace.
#
#   ./install.sh                           # EuroLLM-9B and Qwen3.5-27B, 18 and 56 GB
#   ./install.sh hy-mt3-30b hy-mt3-7b      # download other models, names as in run_earnings.sh
#
#   PYTHON=...       python for the venv, default: python3.12
#   NO_DOWNLOAD=1    don't download the models now, but in the first job
#
# The models go to the HuggingFace cache, set HF_HOME if it should be elsewhere than in ~/.cache.
# EuroLLM is gated: accept the conditions on its HuggingFace page, then run .venv/bin/hf auth login.
# It can be run again after an interruption. No GPU is needed.
#
# This is the vLLM build for CUDA 12.9. The default build on PyPI, which is in ../nemo/p3.12, failed on
# tdll-8gpu1 with "CUDA driver version is insufficient for CUDA runtime version".

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

vllm=0.30.0  # as in ../nemo
cuda=cu129   # vLLM has no build for cu128
wheel=https://github.com/vllm-project/vllm/releases/download/v$vllm/vllm-$vllm+$cuda-cp38-abi3-manylinux_2_28_x86_64.whl
index=https://download.pytorch.org/whl/$cuda

models=("$@")
[ ${#models[@]} -eq 0 ] && models=(eurollm-9b qwen3.5-27b)
for m in "${models[@]}"; do
    case "$m" in
        eurollm-9b|qwen3.5-27b|hy-mt3-30b|hy-mt3-7b) ;;
        *) echo "usage: ./install.sh [eurollm-9b] [qwen3.5-27b] [hy-mt3-30b] [hy-mt3-7b]" >&2; exit 1 ;;
    esac
done

echo "== .venv"
[ -x .venv/bin/pip ] || "${PYTHON:-python3.12}" -m venv .venv
.venv/bin/pip install torch==2.13.0 torchvision==0.28.0 --index-url $index
.venv/bin/pip install "vllm @ $wheel" transformers==5.14.1 --extra-index-url $index

echo "== check"
.venv/bin/python -c "
import torch, transformers, vllm
from vllm import LLM, SamplingParams
print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__,
      '| GPU here:', torch.cuda.is_available())
assert torch.version.cuda.startswith('12.'), 'torch is for CUDA ' + torch.version.cuda"

if [ -z "$NO_DOWNLOAD" ]; then
    for m in "${models[@]}"; do
        echo "== download $m"
        .venv/bin/python -c "
from huggingface_hub import snapshot_download
from run_offline_llm import MODELS
print(snapshot_download(MODELS['$m']['hf']))"
    done
fi
echo "== installed"
