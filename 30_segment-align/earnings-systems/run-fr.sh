#!/bin/bash

if [ -z "$tgt" ]; then
    tgt=fr
# else: the language code set in another entry-point script (run-cs.sh) or bash variable
fi

# Dominik uses the python3 venv named p3.12, others may have it different
if [ "$USER" == "machacek" ]; then
    source ../p3.12/bin/activate 
fi


out=earnings.$tgt.jsonl
python3 ../40_skim_jsonl.py < ../canary-merged.jsonl --lan en $tgt --remove-systems canary_en > $out

# --overwrite
for d in ../../outputs/earnings-25/nemo_streaming/$tgt/asr-* ; do
    s=$(basename $d)
    python ../30_add_and_align_sentences.py --input $out \
        --output $out --name $s --lan $tgt \
        --align vecalign --align-to canary_asr  \
        --split-method embed --split-window 8  \
        --add $d/*$tgt.jsonl
done
