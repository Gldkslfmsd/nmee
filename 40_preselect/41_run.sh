#!/bin/bash
# How the annotated data were created: the preselection by Kimi through the e-INFRA API, October 2026.
# This is a record of finished runs, not a general runner. Outputs that exist are never overwritten.
#
#   date         output                      finished segments   annotations
#   2-3 Oct      out/Kimi_cs.jsonl           22615 of 22671      60_annotations/10_earnings-13.10.
#   3 Oct        out/Kimi_fr.jsonl           22670 of 22671      60_annotations/10_earnings-13.10.
#   9-10 Oct     out/Kimi_pl.jsonl           14799 of 22671      60_annotations/10_earnings-13.10.
#   13-14 Oct    out-lb/Kimi_en+de+fr.jsonl  13640 of 15977      60_annotations/20_lb
#
# The missing segments are failed requests, they were not repeated. The code (prompts.py, harm_llm.py,
# 40_find_harmful_errors.py) is the one of commit 752ef60. The model was the alias "kimi" of the API, Kimi K3
# at that time. The next steps, from these outputs to Pearmut: 50_to-pearmut/10_earnings-kimi.sh, 20_lb/20_lb.sh
#
# The early annotations (GLM, Kimi and gpt-oss-120B, the first 2000 segments, cs) have their own script:
# 60_annotations/early-experiments/01_select-models/run-preselect.sh
#
# The same settings were used for the runs without annotations: Kimi_de and Gemma4_* in out/, GLM in out-lb/.
cd "$(dirname "$0")" || exit 1

preselect() {  # preselect <input> <output> <--show ... --annotate ...>
    local input=$1 output=$2
    shift 2
    [ -e "$output" ] && { echo "$output exists, skipped"; return; }
    [ -n "$E_INFRA_API_TOKEN" ] || { echo "$output: set E_INFRA_API_TOKEN first"; return 1; }
    mkdir -p "$(dirname "$output")"
    python3 40_find_harmful_errors.py --backend einfra --model Kimi \
        --input "$input" --output "$output" "$@" --batch-size 1 --group-size 100
}

# earnings-25, en -> cs, fr, pl: one language per run
for lang in cs fr pl; do
    preselect ../30_segment-align/canary-skimmed.jsonl "out/Kimi_$lang.jsonl" \
        --show canary_asr "canary_$lang" gold_transcript --annotate canary_asr "canary_$lang"
done

# LuxParl, lb -> en, fr, de: all languages in one run
preselect ../30_segment-align/luxparl-segmented/luxparl-merged.jsonl out-lb/Kimi_en+de+fr.jsonl \
    --show gold_transcript luxasr luxmt_en luxmt_fr luxmt_de --annotate luxasr luxmt_en luxmt_fr luxmt_de
