#!/bin/bash
# Adds the offline LLMs (20_systems/offline_llm) to earnings.<lang>.jsonl, as offline-llm-<model> and
# offline-llm-gold+<model> (translated from the gold transcript instead of the ASR).
# Their outputs have one line per segment already, so nothing is aligned: no GPU, no models.
# Systems that are already there are added again. It stops at the beginning if any output is missing.
# Usage: bash add_offline_llm.sh cs|fr|pl
# Run it after add_sst.sh, not at the same time for the same language: the file is changed in place.
set -e -o pipefail
cd "$(dirname "$0")"
t=$1
case "$t" in cs|fr|pl) ;; *) echo "usage: bash add_offline_llm.sh cs|fr|pl" >&2; exit 1;; esac
f=${EARNINGS_FILE:-earnings.$t.jsonl}     # EARNINGS_FILE: another file, for testing
PYTHON=${PYTHON:-../p3.12/bin/python}
docs=290
models="eurollm-9b qwen3.5-27b hy-mt3-7b hy-mt3-30b"

[ -e "$f" ] || { echo "$f does not exist, run add_sst.sh first" >&2; exit 1; }
for m in $models; do
    for s in $m gold+$m; do
        n=$(ls ../../20_systems/offline_llm/$t/$s/*.$t.jsonl 2>/dev/null | wc -l)
        [ $n = $docs ] || { echo "offline_llm/$t/$s: $n files instead of $docs" >&2; exit 1; }
    done
done

for m in $models; do
    for s in $m gold+$m; do
        echo "== $t: adding offline-llm-$s"
        $PYTHON ../30_add_and_align_sentences.py --input "$f" --output "$f" \
            --name "offline-llm-$s" --lan $t --align lines --overwrite \
            --add ../../20_systems/offline_llm/$t/$s/*.$t.jsonl 2>&1 | tail -2
    done
done
