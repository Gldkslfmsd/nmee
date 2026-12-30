#!/bin/bash
# Run AlignAtt4LLM on all Earnings-25 files (testset-segmented).
#
#   ./run_earnings.sh                    # all: cs, fr, pl, each high and low
#   ./run_earnings.sh pl-high cs-low     # only these runs
#
#   <lang>-high   high latency, better quality: chunk 1.5 s
#   <lang>-low    low latency:                  chunk 0.85 s
#
# These are the presets gemma_high_latency and gemma_low_latency of Alignatt4LLM, they differ only in
# the chunk size. They are not the same as high and low in ../sst_canary.
#
# Outputs: <lang>-<high|low>/<doc>.<lang>.jsonl. Finished and locked outputs are skipped, so it can
# be run again after an interruption, or as several parallel jobs.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

runs=("$@")
[ ${#runs[@]} -eq 0 ] && runs=({cs,fr,pl}-{high,low})

for r in "${runs[@]}"; do  # check all before starting
    case "$r" in
        ?*-high|?*-low) ;;
        *) echo "wrong run: $r, expected e.g. pl-high or pl-low" >&2; exit 1 ;;
    esac
done

status=0
for r in "${runs[@]}"; do
    case "$r" in
        *-high) chunk_ms=1500 ;;
        *-low)  chunk_ms=850 ;;
    esac
    echo "== $r: chunk $chunk_ms ms" >&2
    ${PYTHON:-Alignatt4LLM/.venv-inference/bin/python} run_alignatt4llm.py -s en -t "${r%-*}" -o "$r" \
        --chunk-ms $chunk_ms \
        ../../earnings-25/testset-segmented/audio/*.mp3 || status=1
done
exit $status
