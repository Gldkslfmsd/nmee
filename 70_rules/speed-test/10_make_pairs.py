#!/usr/bin/env python3
"""Freeze the checks for the speed test: pairs.jsonl, one (source, translation, rule) per line.

    ./10_make_pairs.py

Takes the spans of ../o3.jsonl where a person chose pass/fail for at least one translation. Of each it takes the
labelled translations and the confirmed harmful one, which must fail. pairs.jsonl stays the same while o3.jsonl is
edited, so that results from different days can be compared; run this again only to start a new series.
The data are from earnings-cs/old: o3.jsonl was made with them. In the files of 31 Dec 2026 the same span keys can
mean other spans.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rule_editor
from llm_verifier import load_systems

DATA = HERE.parent.parent / "65_confirmed-harm" / "earnings-cs" / "old"
systems = load_systems(DATA / "systems.cs.jsonl")
items = {i["key"]: i for i in rule_editor.load_items(DATA / "confirmed.cs.jsonl", systems)}
pairs = []
for line in open(HERE.parent / "o3.jsonl", encoding="utf-8"):
    r = json.loads(line)
    item = items.get(r["key"])
    texts = dict(item["others"]) if item else {}
    labels = {s: v for s, v in (r.get("confirmed") or {}).items() if s in texts}
    for c in r.get("contrastive") or []:
        if c.get("confirmed"):
            texts[c["label"]], labels[c["label"]] = c["text"], c["confirmed"]
    if item and item["span"] != r["span"]:
        sys.exit(f"{r['key']}: the span is {r['span']!r} in o3.jsonl, but {item['span']!r} in {DATA}")
    if not item or not labels or not r.get("rules"):
        continue
    texts[item["ref_system"]], labels[item["ref_system"]] = item["ref_text"], "fail"
    for system, human in labels.items():
        for k, rule in enumerate(r["rules"]):
            pairs.append({"span": r["key"], "system": system, "rule_index": k, "n_rules": len(r["rules"]),
                          "human": human, "is_ref": system == item["ref_system"],
                          "source": item["source"], "translation": texts[system], "rule": rule})
random.Random(1).shuffle(pairs)
with open(HERE / "pairs.jsonl", "w", encoding="utf-8") as f:
    for p in pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"pairs.jsonl: {len(pairs)} checks of {len({(p['span'], p['system']) for p in pairs})} translations")
