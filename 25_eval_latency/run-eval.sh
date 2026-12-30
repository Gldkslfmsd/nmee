#!/bin/bash
# Latency of all simultaneous systems on Earnings-25: Nemo, streaming Canary, AlignAtt4LLM.
#
#   ./run-eval.sh              # cs, fr, pl
#   ./run-eval.sh cs           # only these languages
#   EMISSION=confirmed ./run-eval.sh      # default: first-stable, see eval_latency.py
#
# Results: eval/<emission>/<lang>/<system>/scores.tsv, all in one table: eval/<emission>/scores.tsv
# Finished systems are skipped (remove their directory to run them again), and so are those that don't have
# all the files yet, because the numbers would not be comparable. Several jobs can run in parallel.
# If a job is killed, remove its eval/*/*/*.lock.
cd "$(dirname "$0")" || exit 1

PYTHON=${PYTHON:-../p3.12/bin/python}
EMISSION=${EMISSION:-first-stable}
ref=../outputs/earnings-25/canary_offline/st
langs=${*:-cs fr pl}
failed=0

evaluate() {  # evaluate <lang> <system name> <directory with outputs>
    local lan=$1 name=$2 hyp=$3
    local out=eval/$EMISSION/$lan/$name
    local n_ref n_hyp
    n_ref=$(find -L $ref -name "*.$lan.jsonl" | wc -l)
    n_hyp=$(find -L "$hyp" -maxdepth 1 -name "*.$lan.jsonl" 2>/dev/null | wc -l)
    if [ -e "$out/scores.tsv" ]; then echo "== $lan $name: done"; return; fi
    if [ "$n_hyp" -lt "$n_ref" ]; then echo "== $lan $name: skipped, only $n_hyp of $n_ref files"; return; fi
    mkdir -p "$(dirname "$out")"
    if ! mkdir "$out.lock" 2>/dev/null; then echo "== $lan $name: skipped, locked by another job"; return; fi
    echo "== $lan $name"
    if ! "$PYTHON" eval_latency.py --ref-dir $ref --hyp-dir "$hyp" -l "$lan" -o "$out" --emission "$EMISSION"; then
        echo "== $lan $name: FAILED"
        failed=1
    fi
    rmdir "$out.lock"
}

for lan in $langs; do
    for hyp in ../outputs/earnings-25/nemo_streaming/$lan/asr-*; do
        evaluate $lan "nemo-$(basename "$hyp")" "$hyp"
    done
    for lat in high low; do
        evaluate $lan sst-canary-$lat ../20_systems/sst_canary/$lan-$lat
        evaluate $lan alignatt4llm-$lat ../20_systems/alignatt4llm/$lan-$lat
    done
done

# one table of all finished systems
table=eval/$EMISSION/scores.tsv
for f in eval/$EMISSION/*/*/scores.tsv; do
    [ -e "$f" ] || continue
    d=$(dirname "$f")
    awk -F'\t' -v lan="$(basename "$(dirname "$d")")" -v name="$(basename "$d")" '
        NR == 1 { next }
        { head = head "\t" $1; row = row "\t" $2 }
        END { print "lang\tsystem" head; print lan "\t" name row }' "$f"
done | awk 'NR == 1 || !/^lang\t/' > "$table.$$" && mv "$table.$$" "$table"
cat "$table"
exit $failed
