#!/bin/bash
# Translate the offline Canary ASR, or the gold transcript, of all Earnings-25 files with offline LLMs.
#
#   ./run_earnings.sh qwen3.5-27b           # one model: cs, fr, pl
#   ./run_earnings.sh eurollm-9b cs pl      # only these languages
#   ./run_earnings.sh --gold qwen3.5-27b    # translate the gold transcript instead of the ASR
#
# Models: eurollm-9b, qwen3.5-27b, hy-mt3-30b, hy-mt3-7b
# Outputs: <lang>/<model>/<doc>.<lang>.jsonl, with --gold <lang>/gold+<model>/<doc>.<lang>.jsonl. Finished and locked outputs are skipped.
# Run ./install.sh first.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

source=canary_asr
prefix=
if [ "$1" = --gold ]; then
    source=gold_transcript
    prefix=gold+
    shift
fi
model=$1
shift
case "$model" in
    eurollm-9b|qwen3.5-27b|hy-mt3-30b|hy-mt3-7b) ;;
    *) echo "usage: ./run_earnings.sh [--gold] eurollm-9b|qwen3.5-27b|hy-mt3-30b|hy-mt3-7b [cs] [fr] [pl]" >&2; exit 1 ;;
esac
langs=("$@")
[ ${#langs[@]} -eq 0 ] && langs=(cs fr pl)

status=0
for t in "${langs[@]}"; do
    echo "== $t/$prefix$model" >&2
    ${PYTHON:-.venv/bin/python} run_offline_llm.py --model "$model" -t "$t" --source $source \
        -o "$t/$prefix$model" || status=1
done
exit $status
