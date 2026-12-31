#!/bin/bash
# Is it faster with 3 or 4 parallel requests? Runs group 1 for 6 minutes with 3, 4, 3, 4 and prints the speeds.
# It is a part of the real run: the finished segments are kept, and ./20_run_all.py --group 1 continues.
# Usage: ./25_speed_test.sh [seconds of one part] [more options for 20_run_all.py]
cd "$(dirname "$0")" || exit 1
SEC=${1:-360}; shift
OUT_DIR=${OUT:-llm-outputs}
finished() { cat "$OUT_DIR"/{cs,pl,fr}/*.done 2>/dev/null | wc -l; }
mkdir -p "$OUT_DIR"
for b in 3 4 3 4; do
    before=$(finished); start=$(date +%s)
    timeout -s INT -k 20 "$SEC" ./20_run_all.py --group 1 --batch-size $b "$@" >> "$OUT_DIR/speed_test.log" 2>&1
    n=$(($(finished) - before)); t=$(($(date +%s) - start))
    echo "batch $b: $n segments in $t s, $(awk "BEGIN {printf \"%.2f\", $n / ($t ? $t : 1)}") seg/s"
done
echo "refused because of too many requests (429): $(grep -c 'rate limited' "$OUT_DIR/speed_test.log") messages in $OUT_DIR/speed_test.log"
