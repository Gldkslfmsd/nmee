#!/bin/bash
# Makes confirmed.<lang>.jsonl and systems.<lang>.jsonl for all languages, see README.txt and RESULTS.md.
# Run it again after a change of the annotations or of the aligned outputs of the systems.
#
#   ./make_harm.sh
#
# Confirmed harm: cs and pl: marked by at least 2 annotators. fr and lb: marked by the only annotator.
set -e -o pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT

WORD_BY_WORD=smelly-poker-086    # this pl annotator marked each word: neighbouring words are joined to one span

make() {  # make <dir> <lang> <annotators needed> <aligned systems> <LLM preselection> <raw annotations...>
    local dir=$1 lan=$2 min=$3 systems=$4 input=$5
    shift 5
    mkdir -p "$dir"
    python3 ../60_annotations/pearmut_to_jsonl.py --pearmut "$@" --input "$input" -o "$tmp/gold.jsonl" 2> "$tmp/log" \
        && python3 ../60_annotations/20_only_confirmed.py "$tmp/gold.jsonl" --no-asr --lan "$lan" \
            --min-harmful "$min" --join-neighbours $WORD_BY_WORD -o "$dir/confirmed.$lan.jsonl" 2>> "$tmp/log" \
        && python3 10_filter_harm.py --confirmed "$dir/confirmed.$lan.jsonl" "$systems" \
            -o "$dir/systems.$lan.jsonl" 2>> "$tmp/log" \
        || { cat "$tmp/log"; exit 1; }
    ! grep "NOT IN INPUT" "$tmp/log" || exit 1
    echo "$dir $lan: $(wc -l < "$dir/confirmed.$lan.jsonl") confirmed"
}

A=../60_annotations/10_earnings-13.10./annotations/earnings-kimi
I=../50_to-pearmut/10_earnings-kimi-13.10.
S=../30_segment-align/earnings-systems
make earnings-cs cs 2 $S/earnings.cs.jsonl $I/input/Kimi_cs.jsonl $A-cs-*.jsonl
make earnings-fr fr 1 $S/earnings.fr.jsonl $I/inputs-fr/doc-order.part1.jsonl $A-fr-*.jsonl
make earnings-pl pl 2 $S/earnings.pl.jsonl $I/inputs-pl/doc-order.part1.jsonl $A-pl-*.jsonl
for lan in en fr de; do    # the first pass; a part of en was annotated again by the same person
    make luxparl $lan 1 ../30_segment-align/lb-systems/luxparl-systems.jsonl ../40_preselect/out-lb/Kimi_en+de+fr.jsonl \
        "../60_annotations/20_lb/annotations/luxparl-Kimi_en,de,fr-14.10..jsonl"
done
