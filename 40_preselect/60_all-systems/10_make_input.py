#!/usr/bin/env python3
"""Choose the documents and make one input file for each run: input/<lang>/<system>.jsonl

    python3 10_make_input.py

Documents: the same for all languages and systems, about 4,400 segments. First all that were annotated by people in any
language, then random ones. The list is in docs.txt; if the file exists, it is used and not changed.
4,400 segments: then the 6 systems of group 1 take about 19 hours, and those of group 2 as well.

The LLM must not know which system it judges, so every translation has the name "translation". Segments without the
gold transcript are left out.
"""
import json
import random

import common as c

TARGET = 4400
DOCS = c.HERE / "docs.txt"


def choose(sizes):
    docs = sorted({d for lang in c.LANGS for d in (c.NMEE / f"20_systems/DOA/annotated-docs.{lang}.txt")
                   .read_text(encoding="utf-8").split()})
    rest = sorted(set(sizes) - set(docs))
    random.Random(1).shuffle(rest)
    print(f"annotated by people: {len(docs)} documents, {sum(sizes[d] for d in docs)} segments")
    while sum(sizes[d] for d in docs) + sizes[rest[0]] / 2 < TARGET:
        docs.append(rest.pop(0))
    return docs


for lang in c.LANGS:
    recs = {}
    with open(c.NMEE / f"30_segment-align/earnings-systems/earnings.{lang}.jsonl", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    for r in lines:
        recs.setdefault(r["document"], []).append(r)
    sizes = {d: len(v) for d, v in recs.items()}
    if not DOCS.exists():
        DOCS.write_text("".join(d + "\n" for d in choose(sizes)), encoding="utf-8")
    docs = DOCS.read_text(encoding="utf-8").split()
    segments = [r for d in docs for r in recs[d]]
    segments = [r for r in segments if r["text"][c.GOLD].strip()]
    systems = [s for x, s in c.runs() if x == lang]
    for s in systems:
        out = c.input_path(lang, s)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in segments:
                rec = {k: r[k] for k in ("document", "dataset", "src_language", "audio", "beg", "end", "segmented_by")
                       if k in r}
                rec["systems_info"] = {c.GOLD: {"lan": "en", "is_human": True},
                                       c.TRANSLATION: {"lan": lang, "is_human": False}}
                rec["text"] = {c.GOLD: r["text"][c.GOLD], c.TRANSLATION: r["text"][s]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{lang}: {len(docs)} documents, {len(segments)} segments, {len(systems)} systems")
