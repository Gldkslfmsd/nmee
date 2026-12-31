#!/usr/bin/env python3
"""How long the annotation took, for each annotator, from the actions logged by Pearmut.

    python3 30_time.py

Active time: the sum of the times between two actions on a page. A longer pause counts as 61 seconds, the same
rule as in Pearmut's own dashboard. "pauses to 5 min" shows how much it depends on that limit.
A page that is in several files is counted once. If it was submitted repeatedly, the work of all visits is counted,
but not the time between them.
"""
import collections
import datetime
import glob
import json
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
E = "early-experiments"
CAMPAIGNS = [
    ("en-cs", "10_earnings-13.10./annotations/earnings-kimi-cs-*.jsonl"),
    ("en-fr", "10_earnings-13.10./annotations/earnings-kimi-fr-*.jsonl"),
    ("en-pl", "10_earnings-13.10./annotations/earnings-kimi-pl-*.jsonl"),
    ("lb-en+de+fr", "20_lb/annotations/luxparl-Kimi_en,de,fr-*.jsonl"),
    ("lb-en again", "20_lb/annotations/luxparl-Kimi_en-*.jsonl"),
    ("en-cs, 100 random", f"{E}/04_annotate-all/data/annotations/*.jsonl"),
    ("en-cs, 200 random", "../40_preselect/50_kimi-vs-others/annotations/random-cs-2.jsonl"),
    ("early experiments", f"{E}/0[123]_*/data/annotations/*.jsonl"),
]


def active(steps, limit):
    return sum(min(b - a, limit) for a, b in steps)


def main():
    print(f"{'campaign':20} {'annotator':24} {'pages':>5} {'segments':>8} {'hours':>6} {'s/segment':>9} "
          f"{'pauses to 5 min':>15}  dates")
    for name, pattern in CAMPAIGNS:
        pages = collections.defaultdict(lambda: {"steps": set(), "n": 0})
        records = 0
        for path in sorted(glob.glob(pattern)):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                records += 1
                p = pages[r["user_id"], tuple(i["item_id"] for i in r["item"])]
                times = sorted(a["time"] for a in r.get("actions") or [])
                p["steps"] |= set(zip(times, times[1:]))
                p["n"] = len(r["item"])
        if records != len(pages):
            print(f"{name}: {records} records of {len(pages)} pages", file=sys.stderr)
        for user in dict.fromkeys(u for u, _ in pages):
            P = [p for (u, _), p in pages.items() if u == user]
            if any(not p["steps"] for p in P):
                print(f"{name}, {user}: pages without times: {sum(not p['steps'] for p in P)}", file=sys.stderr)
            n, t = sum(p["n"] for p in P), sum(active(p["steps"], 61) for p in P)
            t5 = sum(active(p["steps"], 300) for p in P)
            days = sorted({datetime.date.fromtimestamp(b).isoformat() for p in P for _, b in p["steps"]})
            print(f"{name:20} {user:24} {len(P):5} {n:8} {t / 3600:6.2f} {t / n:9.0f} {t5 / 3600:15.2f}  "
                  f"{days[0] if days else '-'}..{days[-1] if days else '-'}")


if __name__ == "__main__":
    main()
