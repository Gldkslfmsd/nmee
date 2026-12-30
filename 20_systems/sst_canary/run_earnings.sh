#!/bin/bash
# Run streaming Canary on all Earnings-25 files (testset-segmented).
#
#   ./run_earnings.sh                    # all: cs, fr, pl, each high and low
#   ./run_earnings.sh pl-high cs-low     # only these runs
#
#   <lang>-high   high latency, better quality: chunk 1.5 s, frame threshold 16
#   <lang>-low    low latency:                  chunk 1.5 s, frame threshold 4
#
# Both strip incomplete words: if a part of a word is inside the frame threshold, the whole word
# waits for the next update, as in Sharipov Ortega and Machacek (IWSLT 2026).
#
# Outputs: <lang>-<high|low>/<doc>.<lang>.jsonl. Finished and locked outputs are skipped, so it
# can be run again after an interruption, or as several parallel jobs. When changing the settings
# below, remove or rename the old output dirs first.

chunk=1.5
audio_len=30
beams=5       # 1 = greedy, the default of SimulStreaming

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

runs=("$@")
[ ${#runs[@]} -eq 0 ] && runs=({cs,fr,pl}-{high,low})

for r in "${runs[@]}"; do  # check all before starting
    case "$r" in
        ?*-high|?*-low) ;;
        *) echo "wrong run: $r, expected e.g. pl-high or pl-low" >&2; exit 1 ;;
    esac
done

status=0
for r in "${runs[@]}"; do
    case "$r" in
        *-high) frames=16 ;;
        *-low)  frames=4 ;;
    esac
    echo "== $r: chunk $chunk s, frame threshold $frames, audio buffer $audio_len s, beams $beams, strip incomplete words" >&2
    ${PYTHON:-../../p3.12/bin/python3} run_sst.py -s en -t "${r%-*}" -o "$r" \
        --min-chunk-size $chunk --frame-threshold $frames --audio-max-len $audio_len --beams $beams \
        --strip-incomplete-words \
        ../../earnings-25/testset-segmented/audio/*.mp3 || status=1
done
exit $status
