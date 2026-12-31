#!/usr/bin/env python3
"""All segments of the documents that the Polish annotators annotated -> input.pl.jsonl

Whole documents, not only the annotated segments: the LLM gets many segments in one request, so it must
see the same requests as Kimi did in October. The segments are copied from the input of that run.
"""
import common as c

docs = {r["document"] for r in c.read_jsonl(c.OLD_CAMPAIGN)}
segments = [r for r in c.read_jsonl(c.ALL_SEGMENTS) if r["document"] in docs]
gold = c.old_verdicts()

names = {c.audio(r) for r in segments}
assert len(names) == len(segments), "duplicate segments"
assert set(gold) <= names, "annotated segments missing from the input"
assert not c.missing(c.KIMI, segments), "Kimi didn't finish these documents"

c.write_jsonl(c.INPUT, segments)
print(f"{len(docs)} documents, {len(segments)} segments, {len(gold)} translations with a human verdict "
      f"-> {c.INPUT.name}")
