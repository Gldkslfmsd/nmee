#!/bin/bash
# Inter- and intra-annotator agreement of all campaigns: pearmut_to_jsonl.py, then eval_iaa.py.
#
#   ./30_iaa.sh
#
# Prints the summary tables, the full reports are in iaa/*.txt
#
# Pages that are more than once in one file are corrections, not a second annotation. The last one is used.
cd "$(dirname "$0")" || exit 1
mkdir -p iaa
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT

iaa() {  # iaa <name> <input> <raw annotations...>
    local name=$1 input=$2
    shift 2
    echo "=== $name"
    python3 pearmut_to_jsonl.py --pearmut "$@" --input "$input" -o "$tmp/$name.jsonl" 2> "$tmp/log" \
        || { cat "$tmp/log"; return 1; }
    python3 eval_iaa.py "$tmp/$name.jsonl" > "iaa/$name.txt" || return 1
    grep -q "^summary" "iaa/$name.txt" || echo "no output was rated by two annotators: nothing to compare"
    sed -n '/^summary/,/^$/p' "iaa/$name.txt"
    echo
}

rename() {  # rename <pass> <raw annotations>: the annotator X becomes X/<pass>
    sed -E "s#\"user_id\": \"([^\"]*)\"#\"user_id\": \"\1/$1\"#" "$2" > "$tmp/$1.jsonl"
}

# inter-annotator agreement
A=10_earnings-13.10./annotations/earnings-kimi
I=../50_to-pearmut/10_earnings-kimi-13.10.
iaa inter.earnings-cs $I/input/Kimi_cs.jsonl             $A-cs-*.jsonl
iaa inter.earnings-fr $I/inputs-fr/doc-order.part1.jsonl $A-fr-*.jsonl
# pl: without the first page (15 segments), the annotators discussed it together
cat $A-pl-*.jsonl | grep -v '"item_i": 0[,}]' > "$tmp/pl.jsonl"
iaa inter.earnings-pl $I/inputs-pl/doc-order.part1.jsonl "$tmp/pl.jsonl"

# intra-annotator agreement: LuxParl lb-en, the same annotator annotated the same segments in two campaigns
rename pass1 "20_lb/annotations/luxparl-Kimi_en-14.10..jsonl"
rename pass2 "20_lb/annotations/luxparl-Kimi_en,de,fr-14.10..jsonl"
iaa intra.luxparl ../40_preselect/out-lb/Kimi_en+de+fr.jsonl "$tmp/pass1.jsonl" "$tmp/pass2.jsonl"
