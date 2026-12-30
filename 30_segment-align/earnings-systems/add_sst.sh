#!/bin/bash
# Completes earnings.<lang>.jsonl so that cs, fr and pl have the same systems, aligned in the same way:
#   - canary_asr, canary_<lang>, gold_transcript (created from canary-merged.jsonl if there is no file)
#   - the Nemo systems (asr-*), only those that are missing or incomplete; same options as in run-fr.sh
#   - streaming Canary (sst-canary-high, sst-canary-low) and AlignAtt4LLM (alignatt4llm-high,
#     alignatt4llm-low), always added again
# It stops at the beginning if any of their outputs are missing.
# Usage: bash add_sst.sh cs|fr|pl
# Do not run it twice at once for the same language: the file is changed in place.
set -e
cd "$(dirname "$0")"
t=$1
case "$t" in cs|fr|pl) ;; *) echo "usage: bash add_sst.sh cs|fr|pl" >&2; exit 1;; esac
f=earnings.$t.jsonl
backup=earnings.$t.before-sst.jsonl
source ../p3.12/bin/activate

add() {  # add <system name> <options and files>
    local name=$1; shift
    echo "== $t: adding $name"
    python ../30_add_and_align_sentences.py --input $f --output $f \
        --name "$name" --lan $t \
        --align vecalign --align-to canary_asr \
        --split-method embed --split-window 8 \
        --overwrite "$@"
}
complete() {  # does every segment have a text of this system?
    [ "$(grep -cF "\"$1\": \"" $f)" = "$(wc -l < $f)" ]
}

docs=290
for s in sst_canary alignatt4llm; do
    for lat in high low; do
        n=$(ls ../../20_systems/$s/$t-$lat/*.$t.jsonl 2>/dev/null | wc -l)
        [ $n = $docs ] || { echo "$s/$t-$lat: $n files instead of $docs" >&2; exit 1; }
    done
done

if [ -e $f ]; then
    [ -e $backup ] || cp -p $f $backup
else
    python3 ../40_skim_jsonl.py < ../canary-merged.jsonl --lan en $t --remove-systems canary_en > $f.tmp
    mv $f.tmp $f
fi

for d in ../../outputs/earnings-25/nemo_streaming/$t/asr-*; do
    s=$(basename "$d")
    if complete "$s"; then echo "== $t: $s is already there"; else add "$s" --add "$d"/*$t.jsonl; fi
done

for lat in high low; do
    add sst-canary-$lat --continue-on-error --add ../../20_systems/sst_canary/$t-$lat/*.$t.jsonl
    add alignatt4llm-$lat --continue-on-error --add ../../20_systems/alignatt4llm/$t-$lat/*.$t.jsonl
done
