#!/usr/bin/env python3
"""Join the outputs of all systems into flags.<lang>.jsonl, and check them.

    python3 30_check.py

flags.<lang>.jsonl: one line is one flagged translation, as in the outputs, but with the real name of the system.
The table: how many translations of each system have a flag. This is NOT a ranking of the systems: nobody confirmed
the flags. The check of the LLM: gold+ (no ASR errors) should have fewer flags than the same model with ASR.
"""
import json

import common as c

for lang in c.LANGS:
    lines, table = [], []
    for system in [s for x, s in c.runs() if x == lang]:
        path = c.output_path(lang, system)
        if not path.exists():
            table.append((system, None, 0, 0))
            continue
        flagged = {}                              # a crash can repeat a record: the last one counts
        for r in c.read_jsonl(path):
            flagged[c.key(r)] = r
        for r in flagged.values():
            r["targets"] = [{**t, "system": system} for t in r["targets"]]
            r["annotator"].update(annotated=[system], shown=[c.GOLD, system])
            lines.append(r)
        table.append((system, len(flagged), *c.progress(lang, system)))
    if lines:
        with open(c.OUT / f"flags.{lang}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in lines)
    print(f"\nen-{lang}{'':25} flagged  of segments")
    for system, n, done, total in table:
        if not done:
            print(f"  {system:30} not run")
        else:
            print(f"  {system:30} {n:5}  {done:6}   {n / done:6.1%}" + ("" if done == total else "   INCOMPLETE"))
