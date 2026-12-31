#!/bin/bash
# Run all DOA systems on all Earnings-25 files: Phi-4 and Qwen3-Omni, cs, fr, pl, first high, then low.
#
#   ./run_earnings_all_systems.sh
#   ONLY_ANNOTATED=1 ./run_earnings_all_systems.sh   # only the documents with annotations
#
# Finished and locked outputs are skipped, so it can be run as several parallel jobs. If one system
# fails, the others still run. Qwen3-Omni needs a GPU with 80 GB or more. See run_earnings.sh.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

status=0
for latency in high low; do
    model=qwen3-omni
    MODEL=$model ./run_earnings.sh {cs,fr,pl}-$latency || status=1

    # we won't use phi4 at all because it's bad quality
#    model=phi4
#    MODEL=$model ./run_earnings.sh fr-$latency || status=1
done
exit $status
