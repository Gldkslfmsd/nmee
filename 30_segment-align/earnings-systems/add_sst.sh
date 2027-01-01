#!/bin/bash
# Completes earnings.<lang>.jsonl so that cs, fr and pl have the same systems, aligned in the same way:
#   - canary_asr, canary_<lang>, gold_transcript (created from canary-merged.jsonl if there is no file)
#   - the Nemo systems (asr-*), only those that are missing or incomplete; same options as in run-fr.sh
#   - streaming Canary (sst-canary-high, sst-canary-low), AlignAtt4LLM (alignatt4llm-high,
#     alignatt4llm-low) and DOA with Qwen3-Omni (doa-qwen3-omni-high; low wasn't run), always added again
# It stops at the beginning if any of their outputs are missing.
# Usage: bash add_sst.sh cs|fr|pl                       everything
#        bash add_sst.sh cs|fr|pl doa-qwen3-omni-high   only these systems (one or more), nothing else is changed
# Do not run it twice at once for the same language: the file is changed in place.
set -e
cd "$(dirname "$0")"
t=$1
case "$t" in cs|fr|pl) shift;; *) echo "usage: bash add_sst.sh cs|fr|pl [system ...]" >&2; exit 1;; esac
f=earnings.$t.jsonl
backup=earnings.$t.before-sst.jsonl

sst="sst-canary-high alignatt4llm-high doa-qwen3-omni-high sst-canary-low alignatt4llm-low"
outputs() {  # outputs <system name>: the directory with its outputs
    case "$1" in
        sst-canary-*)         echo ../../20_systems/sst_canary/$t-${1##*-} ;;
        alignatt4llm-*)       echo ../../20_systems/alignatt4llm/$t-${1##*-} ;;
        doa-qwen3-omni-high)  echo ../../20_systems/DOA/qwen3-omni-$t-high ;;
    esac
}
only=("$@")
for s in "${only[@]}"; do
    [[ " $sst " == *" $s "* ]] || { echo "unknown system $s, expected some of: $sst" >&2; exit 1; }
done
[ ${#only[@]} -eq 0 ] || sst="${only[*]}"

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
for s in $sst; do
    n=$(ls $(outputs $s)/*.$t.jsonl 2>/dev/null | wc -l)
    [ $n = $docs ] || { echo "$(outputs $s): $n files instead of $docs" >&2; exit 1; }
done
if [ ${#only[@]} -gt 0 ] && [ ! -e $f ]; then
    echo "$f does not exist, run this without the names of systems first" >&2; exit 1
fi
source ../p3.12/bin/activate

if [ ${#only[@]} -gt 0 ]; then
    :  # the file is changed only by adding the systems
elif [ -e $f ]; then
    [ -e $backup ] || cp -p $f $backup
else
    python3 ../40_skim_jsonl.py < ../canary-merged.jsonl --lan en $t --remove-systems canary_en > $f.tmp
    mv $f.tmp $f
fi

if [ ${#only[@]} -eq 0 ]; then
    for d in ../../outputs/earnings-25/nemo_streaming/$t/asr-*; do
        s=$(basename "$d")
        if complete "$s"; then echo "== $t: $s is already there"; else add "$s" --add "$d"/*$t.jsonl; fi
    done
fi

for s in $sst; do
    add $s --continue-on-error --add $(outputs $s)/*.$t.jsonl
done
for s in $sst; do
    complete $s || { echo "$s: not in all segments, see the errors above" >&2; exit 1; }
done
echo "== $t: finished, in all segments: $sst"
