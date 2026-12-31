#!/bin/bash
# Run the preselection on the annotated Polish documents, with the settings of the October Kimi run.
# Not needed for lb: GLM processed it already in October (../out-lb).
#
#   export E_INFRA_API_TOKEN=...      (or keep the key in ../einfra_key.txt)
#   ./20_run.sh                       only GLM, 4 parallel requests
#   BATCH=8 ./20_run.sh               8 parallel requests
#   ./20_run.sh Kimi                  optional: Kimi again, to see how much Kimi agrees with itself
#
# Writes only to out/ here. The previous runs in ../ are only read, never changed.
# Safe to run again: finished segments are skipped, failed ones are retried.
cd "$(dirname "$0")" || exit 1

OUT=${OUT:-out}
BACKEND=${BACKEND:-einfra}
BATCH=${BATCH:-4}
ROUNDS=${ROUNDS:-5}
KEY=../einfra_key.txt
MODELS=("$@")
[ ${#MODELS[@]} = 0 ] && MODELS=(GLM)

if [ "$BACKEND" = einfra ] && [ -z "$E_INFRA_API_TOKEN" ]; then
    [ -s "$KEY" ] || { echo "set E_INFRA_API_TOKEN, or put the key in $KEY"; exit 1; }
    E_INFRA_API_TOKEN=$(tr -d '[:space:]' < "$KEY")
    export E_INFRA_API_TOKEN
fi

mkdir -p "$OUT"
[ -s input.pl.jsonl ] || python3 10_make_input.py || exit 1
total=$(wc -l < input.pl.jsonl)

failed=0
for MODEL in "${MODELS[@]}"; do
    output=$OUT/${MODEL}_pl.jsonl
    echo "=== $MODEL -> $output"
    [ "$BACKEND" = einfra ] && python3 log_model.py "$MODEL" | tee -a "$OUT/models.log"
    for round in $(seq "$ROUNDS"); do
        python3 ../40_find_harmful_errors.py \
            --backend "$BACKEND" --model "$MODEL" \
            --input input.pl.jsonl --output "$output" --resume \
            --show canary_asr canary_pl gold_transcript \
            --annotate canary_asr canary_pl \
            --group-size 100 --batch-size "$BATCH" || break
        finished=$(($(wc -l < "$output.done") - 1))     # the first line is the settings
        echo "round $round: $finished/$total segments finished"
        [ "$finished" -ge "$total" ] && break
        sleep "${PAUSE:-20}"
    done
    if [ "${finished:-0}" -lt "$total" ]; then
        echo "INCOMPLETE: $MODEL, run this script again"
        failed=1
    fi
    finished=0
done
exit $failed
