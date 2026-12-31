#!/bin/bash
# Run the preselection on annotated segments, with the settings of the October Kimi runs.
#
#   export E_INFRA_API_TOKEN=...         (or keep the key in ../einfra_key.txt)
#   ./20_run.sh pl                       the annotated Polish documents, GLM
#   ./20_run.sh cs-random                the random en-cs segments: GLM, gpt-oss-120B, DeepSeek, qwen3.8-27b
#   ./20_run.sh pl Kimi                  other models: Kimi again, to see how much Kimi agrees with itself
#   BATCH=8 ./20_run.sh ...              8 parallel requests, the default is 4
#
# Models: the short names in EINFRA_MODELS in ../llm_backend.py.
# Not needed for lb: GLM processed it already in October (../out-lb).
#
# Writes only to out/ here. The previous runs in ../ are only read, never changed.
# Safe to run again: finished segments are skipped, failed ones are retried.
cd "$(dirname "$0")" || exit 1

DATASET=$1
shift
MODELS=("$@")
case $DATASET in
pl)        INPUT=input.pl.jsonl        MT=canary_pl MAKE=10_make_input.py           DEFAULT=(GLM) ;;
cs-random) INPUT=input.cs-random.jsonl MT=canary_cs MAKE=11_make_input_cs-random.py
           DEFAULT=(GLM gpt-oss-120B DeepSeek qwen3.8-27b) ;;
*)         sed -n '2,/^cd /{/^#/p}' "$0"; exit 1 ;;
esac
[ ${#MODELS[@]} = 0 ] && MODELS=("${DEFAULT[@]}")

OUT=${OUT:-out}
BACKEND=${BACKEND:-einfra}
BATCH=${BATCH:-4}
ROUNDS=${ROUNDS:-5}
KEY=../einfra_key.txt

if [ "$BACKEND" = einfra ] && [ -z "$E_INFRA_API_TOKEN" ]; then
    [ -s "$KEY" ] || { echo "set E_INFRA_API_TOKEN, or put the key in $KEY"; exit 1; }
    E_INFRA_API_TOKEN=$(tr -d '[:space:]' < "$KEY")
    export E_INFRA_API_TOKEN
fi

mkdir -p "$OUT"
[ -s "$INPUT" ] || python3 "$MAKE" || exit 1
total=$(wc -l < "$INPUT")

failed=0
for MODEL in "${MODELS[@]}"; do
    output=$OUT/${MODEL//\//_}_$DATASET.jsonl          # a name can contain /
    echo "=== $MODEL -> $output"
    [ "$BACKEND" = einfra ] && python3 log_model.py "$MODEL" | tee -a "$OUT/models.log"
    finished=0
    for round in $(seq "$ROUNDS"); do
        python3 ../40_find_harmful_errors.py \
            --backend "$BACKEND" --model "$MODEL" \
            --input "$INPUT" --output "$output" --resume \
            --show canary_asr "$MT" gold_transcript \
            --annotate canary_asr "$MT" \
            --group-size 100 --batch-size "$BATCH" || break
        finished=$(($(wc -l < "$output.done") - 1))     # the first line is the settings
        echo "round $round: $finished/$total segments finished"
        [ "$finished" -ge "$total" ] && break
        sleep "${PAUSE:-20}"
    done
    if [ "$finished" -lt "$total" ]; then
        echo "INCOMPLETE: $MODEL, run this script again"
        failed=1
    fi
done
exit $failed
