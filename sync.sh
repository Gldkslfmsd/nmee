#!/bin/sh
# Copies the data of nmee from the cluster (sol2) to this computer. Run it on the computer, not on sol2.
# Preview: sh sync.sh -n     Copy: sh sync.sh
# - Never replaces a file that is newer here (--update). Files deleted or moved only here come back.
# - Skips audio and files over 20 MB, e.g. 30_segment-align/earnings-systems/earnings.*.jsonl.
# - Code should move through git: commit or push it on the cluster, then pull here.
cd "$(dirname "$0")/.." || exit 1
rsync -avh --update "$@" --max-size=20M --exclude='.git' --exclude='.venv*/' --exclude='*.wav' --exclude='*.WAV' --exclude='*.mp3' --exclude='*.MP3' --exclude='*.flac' --exclude='*.FLAC' sol2:~/work/uedin/mtm26/nmee .
