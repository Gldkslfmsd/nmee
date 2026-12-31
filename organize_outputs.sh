#!/usr/bin/env bash
# Build organized-outputs/<dataset>/<lang-pair>/<NN_stage>/<variant>/<doc>.jsonl
# as RELATIVE symlinks into the existing tree. The old tree is never modified.
#
# Usage (from the nmee repo root):
#   bash organize_outputs.sh            # build / update
#   bash organize_outputs.sh --clean    # delete organized-outputs/ first, then build
#   DRY=1 bash organize_outputs.sh      # only print what would be linked
#
# To add a language or dataset: extend the variables below and, if needed,
# copy one of the blocks.

set -uo pipefail
shopt -s nullglob

OUT=organized-outputs

# ---- configuration --------------------------------------------------------
EARN=earnings25
EARN_SRC=en
EARN_TGTS="cs pl fr"
EARN_DOCS=290
EARN_ROUND=kimi_2026-10-13      # annotation round "13.10." -- check the year

LUX=luxparl
LUX_SRC=lb
LUX_PAIR=lb-en+de+fr
LUX_TGTS="en de fr"
LUX_ROUND=kimi_2026-10-14       # annotation round "14.10." -- check the year
# ---------------------------------------------------------------------------

[[ "${1:-}" == "--clean" ]] && rm -rf "$OUT"

n_linked=0; n_missing=0
link() {  # link <existing source> <destination path>
    local src=$1 dst=$2
    if [[ ! -e $src ]]; then
        echo "MISSING: $src" >&2; ((n_missing++)); return
    fi
    if [[ -n ${DRY:-} ]]; then echo "$dst  <-  $src"; ((n_linked++)); return; fi
    mkdir -p "$(dirname "$dst")"
    ln -srfn "$src" "$dst" && ((n_linked++))
    # progress marker written next to an output (e.g. Kimi_cs.jsonl.done) goes along with it
    if [[ -e $src.done ]]; then
        ln -srfn "$src.done" "$dst.done" && ((n_linked++))
    fi
}
link_dir() {  # link every *.jsonl under <src dir> (recursively) into <dst dir>, keeping subpaths
    local src=$1 dst=$2 f
    [[ -d $src ]] || { echo "MISSING DIR: $src" >&2; ((n_missing++)); return; }
    while IFS= read -r -d '' f; do
        link "$f" "$dst/${f#$src/}"
    done < <(find "$src" -name '*.jsonl' -print0)
}

link_system() {  # link_system <output dir> <destination>: the whole dir, once it has an output
    local src=$1 dst=$2 n
    local files=("$src"/*.jsonl)
    n=${#files[@]}
    if (( n == 0 )); then echo "no outputs yet: $src" >&2; return; fi
    (( n == EARN_DOCS )) || echo "incomplete: $src has $n of $EARN_DOCS documents" >&2
    link "$src" "$dst"
}

############################################################################
# EARNINGS-25
############################################################################
E=$OUT/$EARN

# --- 10_datasets (source side) ---
link earnings-25/testset-full/data.jsonl      $E/$EARN_SRC/10_datasets/full/data.jsonl
link earnings-25/testset-segmented/data.jsonl $E/$EARN_SRC/10_datasets/segmented/data.jsonl

# --- 20_systems: each variant is ONE symlink to the whole system output dir ---
# (nemo eval dirs become a sibling symlink <variant>.eval, so nothing is ever
#  written inside a linked dir, i.e. into the original tree)

# ASR (source side)
link outputs/earnings-25/canary_offline/asr $E/$EARN_SRC/20_systems/canary-offline_asr
for d in outputs/earnings-25/nemo_streaming/asr/*/; do
    d=${d%/}; v=nemo-streaming_asr-$(basename "$d")      # high, low, 01_high, 01_low
    link "$d" $E/$EARN_SRC/20_systems/$v
done
for v in asr-high asr-low; do
    link 20_systems/nemo/eval/$v $E/$EARN_SRC/20_systems/nemo-streaming_$v.eval
done

# ST (per pair)
for t in $EARN_TGTS; do
    P=$E/$EARN_SRC-$t
    # canary_offline/st mixes all ~12 target languages in one dir, so it cannot
    # be linked as a whole per pair: per-file links for this one variant
    for f in outputs/earnings-25/canary_offline/st/*.$t.jsonl; do
        link "$f" $P/20_systems/canary-offline_st/$(basename "$f")
    done
    for d in outputs/earnings-25/nemo_streaming/$t/*/; do
        d=${d%/}; link "$d" $P/20_systems/nemo-streaming_$(basename "$d")
    done
    for d in outputs/earnings-25/nemo_streaming/01_$t/*/; do   # the "01_" reruns, kept apart
        d=${d%/}; link "$d" $P/20_systems/nemo-streaming_01_$(basename "$d")
    done
    for d in 20_systems/nemo/eval/$t-*/; do                    # e.g. cs-asr-low+Qwen3.5-27B
        d=${d%/}; v=nemo-streaming_$(basename "$d"); v=${v/_$t-/_}
        link "$d" $P/20_systems/$v.eval
    done
    # the newer systems have their outputs next to the code, in 20_systems/<system>/.
    # Not linked, because they are old or not used: sst_canary/$t, alignatt4llm/$t (without -high or -low),
    # sst_canary/old-runs, and DOA/$t-{high,low} (Phi-4, dropped for its bad quality)
    for lat in high low; do
        link_system 20_systems/sst_canary/$t-$lat     $P/20_systems/sst-canary_$lat
        link_system 20_systems/alignatt4llm/$t-$lat   $P/20_systems/alignatt4llm_$lat
        link_system 20_systems/DOA/qwen3-omni-$t-$lat $P/20_systems/doa-qwen3-omni_$lat
    done
    for d in 20_systems/offline_llm/$t/*/; do      # <model>, or gold+<model>: from the gold transcript, not ASR
        d=${d%/}; link_system "$d" $P/20_systems/offline-llm_$(basename "$d")
    done
    link_system 20_systems/offline_qwen3omni/$t $P/20_systems/offline-qwen3-omni
done

# --- 30_segment-align ---
for f in 30_segment-align/earnings25/canary/*.jsonl; do
    link "$f" $E/$EARN_SRC/30_segment-align/canary/$(basename "$f")
done
link 30_segment-align/canary-merged.jsonl  $E/$EARN_SRC/30_segment-align/canary-merged.jsonl
link 30_segment-align/canary-skimmed.jsonl $E/$EARN_SRC/30_segment-align/canary-skimmed.jsonl
for t in $EARN_TGTS; do
    f=30_segment-align/earnings-systems/earnings.$t.jsonl
    [[ -e $f ]] && link $f $E/$EARN_SRC-$t/30_segment-align/all.$t.jsonl
done

# --- 40_preselect: only the run in 40_preselect/out is used (out2, out3 skipped);
#     no variant subfolder, file = <Model>.<tgt>.jsonl ---
for t in $EARN_TGTS; do
    for f in 40_preselect/out/*_$t.jsonl; do
        [[ -s $f ]] || { echo "skip empty: $f" >&2; continue; }
        m=$(basename "$f" _$t.jsonl)
        link "$f" $E/$EARN_SRC-$t/40_preselect/$m.$t.jsonl
    done
done

# --- 50_to-pearmut ---
R=50_to-pearmut/10_earnings-kimi-13.10.
link $R/doc-order.part1.jsonl  $E/$EARN_SRC-cs/50_to-pearmut/$EARN_ROUND/doc-order.part1.jsonl
link $R/doc-order.part2.jsonl  $E/$EARN_SRC-cs/50_to-pearmut/$EARN_ROUND/doc-order.part2.jsonl
link $R/input/Kimi_cs.jsonl    $E/$EARN_SRC-cs/50_to-pearmut/$EARN_ROUND/input.Kimi.cs.jsonl
for t in fr pl; do
    for p in 1 2; do
        link $R/inputs-$t/doc-order.part$p.jsonl $E/$EARN_SRC-$t/50_to-pearmut/$EARN_ROUND/doc-order.part$p.jsonl
    done
done
# Pearmut campaign definitions: $R/campaigns/earnings-kimi-<tgt>-13.10.p<N>.json
# (campaigns/data/ was temporary, out-Kimi/ is not used,
#  50_to-pearmut/pearmut/ is the Pearmut repo itself: all ignored)
for t in $EARN_TGTS; do
    for f in $R/campaigns/earnings-kimi-$t-*.json; do
        link "$f" $E/$EARN_SRC-$t/50_to-pearmut/$EARN_ROUND/$(basename "$f")
    done
done

# --- 60_annotations ---
R=60_annotations/10_earnings-13.10.
for t in $EARN_TGTS; do
    A=$E/$EARN_SRC-$t/60_annotations/$EARN_ROUND
    link $R/annotations/earnings-kimi-$t-13.10.p1.jsonl $A/annotations.p1.$t.jsonl
    [[ -e $R/confirmed.$t.jsonl ]] && link $R/confirmed.$t.jsonl $A/confirmed.$t.jsonl
    [[ -e $R/$t.jsonl ]]           && link $R/$t.jsonl           $A/$t.jsonl
done

# --- 65_confirmed-harm ---
for t in $EARN_TGTS; do
    d=65_confirmed-harm/earnings-$t
    [[ -d $d ]] || continue
    for f in $d/*.jsonl; do link "$f" $E/$EARN_SRC-$t/65_confirmed-harm/$EARN_ROUND/$(basename "$f"); done
done

############################################################################
# LUXPARL
############################################################################
L=$OUT/$LUX
LP=$L/$LUX_PAIR

# --- 10_datasets ---
link 10_datasets/lb/gold.jsonl $L/$LUX_SRC/10_datasets/gold/gold.jsonl
for f in 10_datasets/lb/outputs/*.$LUX_SRC.jsonl; do          # source-language files
    link "$f" $L/$LUX_SRC/10_datasets/outputs/$(basename "$f")
done
for t in $LUX_TGTS; do                                         # target-language files
    for f in 10_datasets/lb/outputs/*.$t.jsonl; do
        link "$f" $LP/10_datasets/outputs/$(basename "$f")
    done
done

# --- 20_systems ---
link 20_systems/lb/simple       $LP/20_systems/simple
link 20_systems/lb/with-context $LP/20_systems/with-context
# 20_systems/lb itself also contains simple/ and with-context/, so "base" stays per-file
for f in 20_systems/lb/*.jsonl; do link "$f" $LP/20_systems/base/$(basename "$f"); done
# Gemma MT is split into mt_en/mt_de/mt_fr and renamed, so it stays per-file:
#   Chamber_X_segmented_gemma-4-9-combined.jsonl -> Chamber_X.<tgt>.jsonl
for t in $LUX_TGTS; do
    for f in 10_datasets/lb/nmee_lb/mt_data/mt_$t/*.jsonl; do
        doc=$(basename "$f" _segmented_gemma-4-9-combined.jsonl)
        link "$f" $LP/20_systems/gemma-4-9-mt/$doc.$t.jsonl
    done
done

# --- 30_segment-align ---
for f in 30_segment-align/luxparl-segmented/*.jsonl; do
    link "$f" $L/$LUX_SRC/30_segment-align/segmented/$(basename "$f")
done
link_dir 30_segment-align/luxparl-segmented/embedded $L/$LUX_SRC/30_segment-align/segmented/embedded
link 30_segment-align/lb-systems/luxparl-systems.jsonl $LP/30_segment-align/all.jsonl

# --- 40_preselect ---
for f in 40_preselect/out-lb/*.jsonl; do link "$f" $LP/40_preselect/$(basename "$f"); done

# --- 50_to-pearmut ---
# ordered inputs + all campaign definitions, keeping the subfolders
# (campaigns/ = per-language-subset campaigns; data/ was temporary: ignored)
for f in 50_to-pearmut/20_lb/*.jsonl 50_to-pearmut/20_lb/campaign_*.json \
         50_to-pearmut/20_lb/campaigns/*.json; do
    link "$f" $LP/50_to-pearmut/$LUX_ROUND/${f#50_to-pearmut/20_lb/}
done

# --- 60_annotations ---
link_dir 60_annotations/20_lb $LP/60_annotations/$LUX_ROUND

# --- 65_confirmed-harm ---
for f in 65_confirmed-harm/luxparl/*.jsonl; do link "$f" $LP/65_confirmed-harm/$LUX_ROUND/$(basename "$f"); done

# --- 70_rules ---
for f in 70_rules/lb/*.jsonl; do link "$f" $LP/70_rules/lb-rules/$(basename "$f"); done

############################################################################
# NOT MAPPED YET (unclear dataset / language) -- add when decided:
#   70_rules/{o,o2,o3,v,s,abc,rules,synth-claude,synth-claude2}.jsonl (+ .llm-cache)
#   70_rules/compare-models/...
#   80_eval-harm/old/same_harm.*.jsonl (not used)
#   30_segment-align/format.jsonl, 40_preselect/*.jsonl (root), 60_annotations/*.jsonl (root)
############################################################################

echo "linked: $n_linked   missing: $n_missing   -> $OUT/" >&2
