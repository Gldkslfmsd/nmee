#!/usr/bin/env python3
"""The requests that contain the 100 random en-cs segments -> input.cs-random.jsonl

The 100 segments are spread over many documents. The LLM gets up to 100 segments in one request, so to compare
the models with the October Kimi run, they must see the same whole requests, not only the 100 segments.
"""
import json
import sys
from types import SimpleNamespace

import common as c

sys.path.insert(0, str(c.HERE.parent))
import harm_llm

config = (str(c.KIMI_CS) + ".done")
with open(config, encoding="utf-8") as f:
    args = SimpleNamespace(**json.loads(f.readline()[len("#config "):]), strict_systems=False)


def groups_of(segments):
    return [[ctx["record"] for ctx, _ in g] for g in harm_llm.build_groups(harm_llm.build_views(segments, args), args)]


def names(group):
    return [c.audio(r) for r in group]


sample = {a for a, _ in c.random_verdicts(first_round=True)}
groups = groups_of(c.read_jsonl(c.NMEE / "30_segment-align/canary-skimmed.jsonl"))
wanted = {i for i, g in enumerate(groups) if sample & set(names(g))}

# Two requests of one document with a gap between them could be merged into other requests: fill such gaps
while True:
    chosen = sorted(wanted)
    segments = [r for i in chosen for r in groups[i]]
    if [names(g) for g in groups_of(segments)] == [names(groups[i]) for i in chosen]:
        break
    before = len(wanted)
    for i, j in zip(chosen, chosen[1:]):
        if groups[i][0]["document"] == groups[j][0]["document"]:
            wanted |= set(range(i, j))
    assert len(wanted) > before, "can't keep the requests of October"

assert sample <= {c.audio(r) for r in segments}
c.write_jsonl(c.INPUT_CS_RANDOM, segments)
print(f"{len(sample)} random segments in {len(chosen)} requests, {len(segments)} segments -> {c.INPUT_CS_RANDOM.name}")
