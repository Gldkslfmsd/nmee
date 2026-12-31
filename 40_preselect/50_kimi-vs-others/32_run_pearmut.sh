#!/bin/bash
# Runs the campaign random-cs-2 in Pearmut on this computer: bash 32_run_pearmut.sh [--port 8002]
# The first run installs our fork (../../50_to-pearmut/pearmut) into pearmut-venv/; Python 3.12 or newer is needed.
# To reinstall after a change of the fork: rm -r pearmut-venv
# Annotations: out/pearmut/data/annotations/random-cs-2.jsonl. Don't run two servers at once, they write to the same files.
# Stop it with Ctrl+C. If it was killed, it leaves out/pearmut/data/.lock: remove it when no other server is running.
set -e
cd "$(dirname "$(readlink -f "$0")")"
here=$PWD
py=$here/pearmut-venv/bin/python
work=$here/out/pearmut

# a venv works only with the Python that made it, so it is made again when it doesn't start here
if ! "$py" -c 'import pearmut.cli' 2>/dev/null; then
    echo "installing Pearmut into $here/pearmut-venv"
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 12) and "Python 3.12 or newer is needed")'
    python3 -m venv --clear pearmut-venv
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    cp -r ../../50_to-pearmut/pearmut "$tmp/"      # pip would leave build/ in the source
    "$py" -m pip install -q "$tmp/pearmut" > pearmut-venv/install.log 2>&1 || { cat pearmut-venv/install.log; exit 1; }
fi

mkdir -p "$work/data/assets"
[ -e "$work/data/assets/earnings-25" ] ||
    ln -s ../../../../../../50_to-pearmut/data/assets/earnings-25 "$work/data/assets/earnings-25"
cd "$work"
[ -e data/campaigns/random-cs-2.json ] || "$here/pearmut-venv/bin/pearmut" add "$here/out/random-cs-2.json"
if [ -e data/.lock ]; then
    echo "Pearmut is already running here or in the sandbox (process $(cat data/.lock))."
    echo "If you are sure that it isn't: rm $work/data/.lock"
    exit 1
fi
echo "annotate: http://localhost:8001/annotate?campaign_id=random-cs-2&user_id=condemned-gherkin-648  (8001 = default port)"
"$here/pearmut-venv/bin/pearmut" run "$@"
