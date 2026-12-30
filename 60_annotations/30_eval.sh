#!/bin/bash
# How precise is the LLM preselection (Kimi) in the main campaigns: pearmut_to_jsonl.py, then eval.py.
#
#   ./30_eval.sh
#
# Prints the results of the translations, the full reports are in eval/*.txt
#
# With more annotators, an output is harmful only if all who saw it marked an error in it. Undecidable counts
# as not harmful. Only preselected segments were annotated, so the recall is only within them.
cd "$(dirname "$0")" || exit 1
mkdir -p eval
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT

evaluate() {  # evaluate <name> <input> <all segments, or ""> <raw annotations...>
    local name=$1 input=$2 all=$3
    shift 3
    echo "=== $name"
    python3 pearmut_to_jsonl.py --pearmut "$@" --input "$input" -o "$tmp/$name.jsonl" 2> "$tmp/log" \
        || { cat "$tmp/log"; return 1; }
    python3 eval.py "$tmp/$name.jsonl" ${all:+--input-segments "$all"} > "eval/$name.txt" || return 1
    cat "eval/$name.txt"
    echo
}

A=10_earnings-13.10./annotations/earnings-kimi
I=../50_to-pearmut/10_earnings-kimi-13.10.
S=../30_segment-align/earnings-systems
evaluate earnings-cs $I/input/Kimi_cs.jsonl             $S/earnings.cs.jsonl $A-cs-*.jsonl
evaluate earnings-fr $I/inputs-fr/doc-order.part1.jsonl $S/earnings.fr.jsonl $A-fr-*.jsonl
evaluate earnings-pl $I/inputs-pl/doc-order.part1.jsonl $S/earnings.pl.jsonl $A-pl-*.jsonl
# the en-only campaign has the same segments again, see 30_iaa.sh
evaluate luxparl ../40_preselect/out-lb/Kimi_en+de+fr.jsonl "" "20_lb/annotations/luxparl-Kimi_en,de,fr-14.10..jsonl"
