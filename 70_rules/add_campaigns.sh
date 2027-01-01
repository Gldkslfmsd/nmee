#!/bin/bash
# Adds the six campaigns with the confirmed harm (../65_confirmed-harm) to rules_server.py.
#
#   ./add_campaigns.sh anna ben      with these users in all of them
#
# A campaign that already exists is left as it is.
cd "$(dirname "$0")"
for pair in en-cs en-pl en-fr lb-en lb-de lb-fr; do
    lan=${pair#*-}
    dir=../65_confirmed-harm/earnings-$lan
    [[ $pair == lb-* ]] && dir=../65_confirmed-harm/luxparl
    ./rules_server.py add $pair $dir/confirmed.$lan.jsonl --systems $dir/systems.$lan.jsonl --users "$@" 2>&1 \
        | grep -v '^--systems:'
done
