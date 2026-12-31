#!/bin/bash
# Translate all Earnings-25 files with offline Qwen3-Omni.
#
#   ./run_earnings.sh           # cs, fr, pl
#   ./run_earnings.sh pl        # only these languages
#
# Outputs: <lang>/<doc>.<lang>.jsonl. Finished and locked outputs are skipped, so it can be run again after
# an interruption, or as several parallel jobs. Run ./install.sh first.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

langs=("$@")
[ ${#langs[@]} -eq 0 ] && langs=(cs fr pl)

status=0
for t in "${langs[@]}"; do
    echo "== $t" >&2
    ${PYTHON:-../offline_llm/.venv/bin/python} run_offline_qwen3omni.py -t "$t" -o "$t" || status=1
done
exit $status
