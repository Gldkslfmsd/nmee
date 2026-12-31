#!/bin/bash
# Preselection of a whole dataset through the e-INFRA API.
#
#   export E_INFRA_API_TOKEN=...          (or keep the key in einfra_key.txt)
#   ./41_run.sh earnings <outdir> <model> <language...>
#   ./41_run.sh luxparl  <outdir> <model>
#
#   ./41_run.sh earnings out-new Kimi cs pl      -> out-new/Kimi_cs.jsonl, out-new/Kimi_pl.jsonl
#   ./41_run.sh luxparl  out-lb-new GLM          -> out-lb-new/GLM_en+de+fr.jsonl
#   BATCH=4 ./41_run.sh ...                      4 parallel requests
#
# Use a new outdir for a new run. With an existing one, the unfinished segments are added to it (--resume).
# Models: the short names in EINFRA_MODELS in llm_backend.py.
cd "$(dirname "$0")" || exit 1
[ $# -ge 3 ] || { sed -n '2,/^cd /{/^#/p}' "$0"; exit 1; }
dataset=$1 outdir=$2 model=$3
shift 3
mkdir -p "$outdir"

if [ "${BACKEND:-einfra}" = einfra ] && [ -z "$E_INFRA_API_TOKEN" ]; then
    [ -s einfra_key.txt ] || { echo "set E_INFRA_API_TOKEN, or put the key in einfra_key.txt"; exit 1; }
    E_INFRA_API_TOKEN=$(tr -d '[:space:]' < einfra_key.txt)
    export E_INFRA_API_TOKEN
fi

run() {  # run <input> <output> <asr> <translations...>
    local input=$1 output=$2
    shift 2
    echo "=== $model -> $output"
    python3 40_find_harmful_errors.py --backend "${BACKEND:-einfra}" --model "$model" \
        --input "$input" --output "$output" --resume \
        --show "$@" gold_transcript --annotate "$@" \
        --group-size 100 --batch-size "${BATCH:-1}" || return 1
    local finished=$(($(wc -l < "$output.done") - 1)) total=$(wc -l < "$input")
    echo "$finished/$total segments finished"
    [ "$finished" -ge "$total" ] || { echo "INCOMPLETE, run the same command again"; return 1; }
}

status=0
case $dataset in
earnings)
    [ $# -ge 1 ] || { echo "which languages?"; exit 1; }
    for lang in "$@"; do
        run ../30_segment-align/canary-skimmed.jsonl "$outdir/${model}_$lang.jsonl" \
            canary_asr "canary_$lang" || status=1
    done ;;
luxparl)
    run ../30_segment-align/luxparl-segmented/luxparl-merged.jsonl "$outdir/${model}_en+de+fr.jsonl" \
        luxasr luxmt_en luxmt_fr luxmt_de || status=1 ;;
*)  echo "unknown dataset: $dataset"; exit 1 ;;
esac
exit $status
