#!/bin/bash
# Prepare offline Qwen3-Omni. It uses the vLLM in ../offline_llm/.venv, only the packages for reading audio
# are added there. The model (70 GB) is the same as in ../DOA, so it is downloaded only if it isn't in the
# HuggingFace cache yet.
#
#   ./install.sh
#   NO_DOWNLOAD=1 ./install.sh    # download the model in the first job
#
# If ../offline_llm isn't installed, run ../offline_llm/install.sh first. No GPU is needed.

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

python=../offline_llm/.venv/bin/python
[ -x $python ] || { echo "no $python, run ../offline_llm/install.sh first" >&2; exit 1; }

$python -m pip install av scipy soundfile soxr

echo "== check"
$python -c "
import av, scipy, soundfile, soxr, vllm
import run_offline_qwen3omni
print('vllm', vllm.__version__, '| soundfile', soundfile.__version__, soundfile.__libsndfile_version__)
assert 'MP3' in soundfile.available_formats(), 'libsndfile cannot read mp3'"

if [ -z "$NO_DOWNLOAD" ]; then
    echo "== download the model"
    $python -c "
from huggingface_hub import snapshot_download
from run_offline_qwen3omni import MODEL
print(snapshot_download(MODEL))"
fi
echo "== installed"
