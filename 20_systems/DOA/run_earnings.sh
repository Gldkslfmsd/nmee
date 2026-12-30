#!/bin/bash
# Run DOA on all Earnings-25 files (testset-segmented).
#
#   ./run_earnings.sh                    # all: cs, fr, pl, first high, then low
#   ./run_earnings.sh pl-high cs-low     # only these runs
#   ONLY_ANNOTATED=1 ./run_earnings.sh   # only the documents in annotated-docs.<lang>.txt
#   MODEL=qwen3-omni ./run_earnings.sh   # Qwen3-Omni, into qwen3-omni-<run>. Default: phi4
#
#   <lang>-high   high latency, better quality: chunk 1 s, cutoff 25 frames
#   <lang>-low    low latency:                  chunk 1 s, cutoff 5 frames
#
# These are the high and low latency of the paper. They are not the same as high and low in the other
# systems.
#
# Documents with annotations go first, because they are needed for the evaluation of harm. It is slow,
# see README.txt.
#
# Outputs: <lang>-<high|low>/<doc>.<lang>.jsonl. Finished and locked outputs are skipped, so it can
# be run again after an interruption, or as several parallel jobs.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

audio=../../earnings-25/testset-segmented/audio
model=${MODEL:-phi4}
case "$model" in
    phi4)       prefix="";            python=.venv-phi4/bin/python ;;
    qwen3-omni) prefix="qwen3-omni-"; python=.venv-qwen3-omni/bin/python ;;
    *) echo "wrong MODEL: $model, expected phi4 or qwen3-omni" >&2; exit 1 ;;
esac

runs=("$@")
[ ${#runs[@]} -eq 0 ] && runs=({cs,fr,pl}-high {cs,fr,pl}-low)

for r in "${runs[@]}"; do  # check all before starting
    case "$r" in
        ?*-high|?*-low) ;;
        *) echo "wrong run: $r, expected e.g. pl-high or pl-low" >&2; exit 1 ;;
    esac
done

status=0
for r in "${runs[@]}"; do
    case "$r" in
        *-high) frames=25 ;;
        *-low)  frames=5 ;;
    esac
    lang=${r%-*}
    files=()
    if [ -e "annotated-docs.$lang.txt" ]; then
        while read -r doc; do files+=("$audio/$doc.mp3"); done < "annotated-docs.$lang.txt"
    elif [ -n "$ONLY_ANNOTATED" ]; then
        echo "no annotated-docs.$lang.txt" >&2; exit 1
    fi
    # the annotated ones are here again, but they are skipped then
    [ -n "$ONLY_ANNOTATED" ] || files+=("$audio"/*.mp3)
    echo "== $prefix$r: $model, chunk 1 s, cutoff $frames frames, ${#files[@]} files" >&2
    ${PYTHON:-$python} run_doa.py --model "$model" -s en -t "$lang" -o "$prefix$r" \
        --chunk-size 1 --cutoff-frames $frames "${files[@]}" || status=1
done
exit $status
