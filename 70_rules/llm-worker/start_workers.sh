#!/bin/bash
# Starts LLM workers (worker.py) on the GPUs of the ÚFAL cluster with qsubmit, each as one job.
#
#   ./start_workers.sh https://the.public.url        one worker
#   ./start_workers.sh https://the.public.url 3      three workers
#
# First write the worker key, printed by rules_server.py, to worker_key.txt in this directory.
# Logs: logs/llm-worker.o<job>. Stop: scancel --name=llm-worker, or scancel <job>
#
# Settings, e.g.: GPUS=2 GPU_MEM=40g ./start_workers.sh https://the.public.url
#   GPUS      for one worker (default 1)
#   GPU_MEM   memory of each GPU, at least (default 80g; Gemma 4 31B needs 62 GB and some more for the requests)
#   MEM       memory of the computer (default 64g)
#   QUEUE     e.g. 'gpu-ms*' (default: all GPU queues)
#   PARALLEL  requests at the same time for one worker (default 32)
#   MODEL     (default google/gemma-4-31B-it), the same as rules_server.py --model
#   MAX_WAIT  minutes without the server, then the worker ends and frees the GPU (default 120)
#   VENV      Python environment with vLLM (default ../../p3.12)
set -eu
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n '2,/^set/p' "$0" | grep '^#' | cut -c3-; exit 1; }
url=$1
n=${2:-1}
GPUS=${GPUS:-1}
VENV=$(realpath "${VENV:-../../p3.12}")
[ -n "${WORKER_KEY:-}" ] || [ -s worker_key.txt ] || { echo "write the worker key to $PWD/worker_key.txt" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "no Python in $VENV, set VENV" >&2; exit 1; }
command -v qsubmit > /dev/null || { echo "no qsubmit here, run this on the cluster" >&2; exit 1; }
cmd=$(printf '%q ' "$VENV/bin/python" -u worker.py "$url" --gpus "$GPUS" --parallel "${PARALLEL:-32}" \
    --model "${MODEL:-google/gemma-4-31B-it}" --max-wait "${MAX_WAIT:-120}")
for ((i = 0; i < n; i++)); do
    qsubmit --jobname llm-worker --logdir logs --gpus="$GPUS" -M "${GPU_MEM:-80g}" -m "${MEM:-64g}" --cpus=4 \
        ${QUEUE:+--queue "$QUEUE"} "$cmd"
done
