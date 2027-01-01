#!/usr/bin/env python3
"""Make testset.jsonl from the finished items of one annotator in rules_server.py.

    ./10_make_testset.py                      campaign en-cs-earnings, user dm
    ./10_make_testset.py CAMPAIGN USER ...    others; several pairs are joined

Run it again when more items are finished: 20_judge_test.py then asks only the new checks.
One line = one different translation of one item, with its rules and the person's verdict. The confirmed harmful
translation is always fail, the others are as in "Your judgement". It only reads the files of the server.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm_verifier import load_systems
from rule_editor import load_items


def main():
    args = sys.argv[1:] or ["en-cs-earnings", "dm"]
    if len(args) % 2 or args[0].startswith("-"):
        sys.exit(__doc__)
    out, n_items, n_same = [], 0, 0
    for campaign, user in zip(args[::2], args[1::2]):
        d = HERE.parent / "server-data" / "campaigns" / campaign
        systems = d / "systems.jsonl"
        items = {i["key"]: i for i in load_items(d / "confirmed.jsonl", load_systems(systems) if systems.exists() else None)}
        for line in open(d / "annotations" / f"{user}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("decision") != "finished":
                continue
            n_items += 1
            it = items[r["key"]]
            rows = [(it["ref_system"], it["ref_text"], "fail")]
            rows += [(s, t, r["confirmed"].get(s)) for s, t in it["others"].items()]
            rows += [(c["label"], c["text"], c.get("confirmed")) for c in r.get("contrastive") or []]
            texts = {}
            for system, text, human in rows:
                if human not in ("pass", "fail"):
                    sys.exit(f"{r['key']}: no judgement of {system}")
                t = texts.setdefault(text, {"systems": [], "human": human})
                if t["human"] != human:
                    print(f"WARNING: {r['key']}: the same translation is pass and fail ({', '.join(t['systems'])}; "
                          f"{system}), left out", file=sys.stderr)
                    t["human"] = None
                t["systems"].append(system)
            n_same += len(rows) - len(texts)
            out += [{"item": f"{campaign}/{user}/{r['key']}", "source": it["source"], "span": it["span"],
                     "rules": r["rules"], "translation": text, **t, "written_with": r.get("verified_with")}
                    for text, t in texts.items() if t["human"]]
    with open(HERE / "testset.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    fails = sum(o["human"] == "fail" for o in out)
    print(f"testset.jsonl: {n_items} finished items, {len(out)} different translations ({fails} fail, {len(out) - fails} "
          f"pass; {n_same} repeated ones joined), {sum(len(o['rules']) for o in out)} checks for a model")
    print("written with the AI judge: " + ", ".join(sorted({str(o["written_with"]) for o in out})))


if __name__ == "__main__":
    main()
