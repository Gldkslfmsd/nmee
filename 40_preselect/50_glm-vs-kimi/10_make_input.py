#!/usr/bin/env python3
"""All segments of the documents that the Polish annotators annotated -> input.pl.jsonl

Whole documents, not only the annotated segments: the LLM gets many segments in one request, so it must
see the same requests as Kimi did in October. The segments are copied from the input of that run.
Only for pl. For lb, GLM processed everything already in October.
"""
import common as c

ALL_SEGMENTS = c.NMEE / "30_segment-align/canary-skimmed.jsonl"      # the input of the October Kimi run

d = c.DATASETS["pl"]
docs = {r["document"] for r in c.read_jsonl(d.old_campaign)}
segments = [r for r in c.read_jsonl(ALL_SEGMENTS) if r["document"] in docs]
gold = d.old_verdicts()

names = {c.audio(r) for r in segments}
assert len(names) == len(segments), "duplicate segments"
assert {a for a, _ in gold} <= names, "annotated segments missing from the input"
assert not c.missing(d.kimi, segments), "Kimi didn't finish these documents"

c.write_jsonl(c.INPUT_PL, segments)
print(f"{len(docs)} documents, {len(segments)} segments, {len(gold)} translations with a human verdict "
      f"-> {c.INPUT_PL.name}")
