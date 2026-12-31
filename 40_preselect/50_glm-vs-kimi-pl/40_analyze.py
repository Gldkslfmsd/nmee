#!/usr/bin/env python3
"""GLM vs. Kimi on the Polish translations, against the human verdicts.

    python3 40_analyze.py [--any]

Works in two stages:
  1. after 20_run.sh: with the October verdicts only. They exist only for what Kimi flagged, so the
     precision of GLM is too optimistic, but it shows how many of the confirmed errors GLM finds.
  2. with the export of the GLM campaign in annotations/*.jsonl: the real precision of GLM.

A translation is harmful if all annotators who saw it marked an error (--any: at least one).
Intervals are 95 %, from a bootstrap over whole documents.
"""
import argparse
import random
import sys
from collections import Counter

import common as c

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--any", action="store_true", help="harmful = marked by at least one annotator")
args = ap.parse_args()

is_harmful = (lambda v: "harmful" in v.values()) if args.any else c.harmful

segments = c.read_jsonl(c.INPUT)
doc_of = {c.audio(r): r["document"] for r in segments}
docs = sorted(set(doc_of.values()))

runs = {"Kimi": {a for a in c.flagged(c.read_jsonl(c.KIMI)) if a in doc_of}}
for name, model in (("GLM", "GLM"), ("Kimi again", "Kimi")):
    path = c.OUT / f"{model}_pl.jsonl"
    if not path.exists():
        continue
    left = c.missing(path, segments)
    if left:
        print(f"WARNING: {name}: {len(left)} of {len(segments)} segments not finished, "
              f"the numbers below are not final")
    runs[name] = c.flagged(c.read_jsonl(path))
if "GLM" not in runs:
    sys.exit("no output of GLM, run ./20_run.sh first")

old = c.old_verdicts()
files = sorted(c.NEW_ANNOTATIONS.glob("*.jsonl"))
new = c.verdicts(files, c.CAMPAIGN_INPUT) if files else {}
gold = {a: is_harmful(v) for a, v in {**new, **old}.items()}      # controls: the October verdict counts
confirmed = {a for a, h in gold.items() if h}

# Bootstrap: the same resampled documents for every number, so that differences are paired
rng = random.Random(1)
SAMPLES = [Counter(rng.choices(docs, k=len(docs))) for _ in range(2000)]


def ratio(num, den, weights=None):
    w = (lambda a: weights[doc_of[a]]) if weights else (lambda a: 1)
    d = sum(map(w, den))
    return sum(map(w, num)) / d if d else None


def interval(f):
    vals = sorted(v for v in map(f, SAMPLES) if v is not None)
    return f"{100 * vals[int(0.025 * len(vals))]:.0f}..{100 * vals[int(0.975 * len(vals)) - 1]:.0f}" if vals else "-"


def show(label, num, den):
    if not den:
        print(f"  {label:42} -")
        return
    print(f"  {label:42} {len(num):4} / {len(den):4} = {100 * ratio(num, den):3.0f} %  "
          f"({interval(lambda s: ratio(num, den, s))})")


def difference(label, x, y):
    """x, y: (num, den)"""
    if x[1] and y[1]:
        def f(s=None):
            a, b = ratio(*x, s), ratio(*y, s)
            return None if a is None or b is None else a - b
        print(f"  {label:42} {100 * f():+.0f} points  ({interval(f)})")


print(f"\n{len(docs)} documents, {len(segments)} segments, {c.SYSTEM}; harmful = "
      f"{'at least one annotator' if args.any else 'all annotators'}")

print("\nFLAGGED TRANSLATIONS")
for name, f in runs.items():
    print(f"  {name:12} {len(f):4}, with a human verdict {len(f & set(gold)):4}, without {len(f - set(gold)):4}")

G, K = runs["GLM"], runs["Kimi"]
judged = set(gold)
unjudged = len(G - judged)
print("\nPRECISION: confirmed / flagged and judged")
for name, f in runs.items():
    show(name, f & confirmed, f & judged)
show("flagged by both GLM and Kimi", G & K & confirmed, G & K & judged)
show("only by GLM", (G - K) & confirmed, (G - K) & judged)
show("only by Kimi", (K - G) & confirmed, (K - G) & judged)
difference("GLM minus Kimi", (G & confirmed, G & judged), (K & confirmed, K & judged))
if unjudged:
    print(f"  NOTE: {unjudged} translations flagged by GLM have no verdict. Kimi didn't flag "
          f"{len((G - judged) - K)} of them, and those\n  are usually confirmed less often, so the "
          f"precision of GLM is probably too high here.")
    n, k = len(G), len(G & confirmed)
    print(f"  Limits for all {n} flags of GLM: {100 * k / n:.0f} % if none of the {unjudged} is harmful, "
          f"{100 * (k + unjudged) / n:.0f} % if all are.")

print("\nFOUND ERRORS: found / confirmed errors that Kimi flagged in October")
base = K & confirmed
for name, f in runs.items():
    if name != "Kimi":
        show(name, f & base, base)
if "Kimi again" in runs:
    A = runs["Kimi again"]
    difference("GLM minus Kimi again", (G & base, base), (A & base, base))
print("  (October Kimi is 100 % by definition"
      + ("; 'Kimi again' is the fair comparison for GLM)" if "Kimi again" in runs else ")"))

if files and not unjudged:
    pool = (G | K) & confirmed
    print("\nFOUND ERRORS: found / all confirmed errors that GLM or Kimi flagged")
    show("GLM", G & pool, pool)
    show("Kimi", K & pool, pool)
    difference("GLM minus Kimi", (G & pool, pool), (K & pool, pool))
    print("  (errors that both models missed are not known, so the real recall is lower)")

both = set(old) & set(new)
if both:
    same = sum(is_harmful(old[a]) == is_harmful(new[a]) for a in both)
    pairs = [(old[a][u] == "harmful", new[a][u] == "harmful") for a in both for u in old[a] if u in new[a]]
    print("\nCONTROLS: translations judged in October and again now")
    print(f"  the same combined verdict      {same} / {len(both)}")
    if pairs:
        print(f"  the same annotator agrees      {sum(x == y for x, y in pairs)} / {len(pairs)}")
        print(f"  harmful then / now             {sum(x for x, _ in pairs)} / {sum(y for _, y in pairs)}")
