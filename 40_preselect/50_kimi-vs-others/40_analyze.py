#!/usr/bin/env python3
"""GLM vs. Kimi on the translations, against the human verdicts.

    python3 40_analyze.py pl|lb [--any]

Works in two stages:
  1. with the October verdicts only. They exist only for what Kimi flagged, so the precision of GLM is too
     optimistic, but it shows how many of the confirmed errors GLM finds.
  2. with the export of the new campaign in annotations/: the real precision of GLM.

A translation is harmful if all annotators who saw it marked an error (--any: at least one).
Intervals are 95 %, from a bootstrap over whole documents. lb has only one annotated document, so there it is
over its 5-minute blocks: the intervals don't show how much other documents would differ.
"""
import argparse
import random
import sys
from collections import Counter

import common as c

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dataset", choices=c.DATASETS)
ap.add_argument("--any", action="store_true", help="harmful = marked by at least one annotator")
args = ap.parse_args()
d = c.DATASETS[args.dataset]

is_harmful = (lambda v: "harmful" in v.values()) if args.any else c.harmful

if not d.segments_path.exists():
    sys.exit(f"no {d.segments_path.name}, run ./20_run.sh pl first")
segments = d.segments()
block_of = {c.audio(r): d.block(r) for r in segments}
blocks = sorted(set(block_of.values()))


def load(path):
    return {u for u in c.flagged(c.read_jsonl(path), d.systems) if u[0] in block_of}


runs = {"Kimi": load(d.kimi)}
for name, path in (("GLM", d.glm), ("Kimi again", d.kimi_again)):
    if path is None or not path.exists():
        continue
    left = c.missing(path, segments)
    if left:
        print(f"WARNING: {name}: {len(left)} of {len(segments)} segments not finished, "
              f"the numbers below are not final")
    runs[name] = load(path)
if "GLM" not in runs:
    sys.exit("no output of GLM, run ./20_run.sh pl first")

old, new = d.old_verdicts(), d.new_verdicts()
gold = {u: is_harmful(v) for u, v in {**new, **old}.items()}      # controls: the October verdict counts

# Bootstrap: the same resampled blocks for every number, so that differences are paired
rng = random.Random(1)
SAMPLES = [Counter(rng.choices(blocks, k=len(blocks))) for _ in range(2000)]


def ratio(num, den, weights=None):
    w = (lambda u: weights[block_of[u[0]]]) if weights else (lambda u: 1)
    n = sum(map(w, den))
    return sum(map(w, num)) / n if n else None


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


def report(title, systems):
    def only(units):
        return {u for u in units if u[1] in systems}

    R = {name: only(f) for name, f in runs.items()}
    G, K = R["GLM"], R["Kimi"]
    judged = only(gold)
    confirmed = {u for u in judged if gold[u]}

    print(f"\n===== {title} =====\n\nFLAGGED TRANSLATIONS")
    for name, f in R.items():
        print(f"  {name:12} {len(f):4}, with a human verdict {len(f & judged):4}, without {len(f - judged):4}")

    print("\nPRECISION: confirmed / flagged and judged")
    for name, f in R.items():
        show(name, f & confirmed, f & judged)
    show("flagged by both GLM and Kimi", G & K & confirmed, G & K & judged)
    show("only by GLM", (G - K) & confirmed, (G - K) & judged)
    show("only by Kimi", (K - G) & confirmed, (K - G) & judged)
    difference("GLM minus Kimi", (G & confirmed, G & judged), (K & confirmed, K & judged))
    unjudged = {name: len(R[name] - judged) for name in ("GLM", "Kimi")}
    if unjudged["GLM"]:
        print(f"  NOTE: {unjudged['GLM']} translations flagged by GLM have no verdict. Kimi didn't flag "
              f"{len((G - judged) - K)} of them, and those\n  are usually confirmed less often, so the "
              f"precision of GLM is probably too high here.")
    for name, n in unjudged.items():
        if n:
            k, size = len(R[name] & confirmed), len(R[name])
            print(f"  Limits for all {size} flags of {name}: {100 * k / size:.0f} % if none of the {n} is harmful, "
                  f"{100 * (k + n) / size:.0f} % if all are.")

    print("\nFOUND ERRORS: found / confirmed errors that Kimi flagged in October")
    base = K & confirmed
    for name, f in R.items():
        if name != "Kimi":
            show(name, f & base, base)
    if "Kimi again" in R:
        A = R["Kimi again"]
        difference("GLM minus Kimi again", (G & base, base), (A & base, base))
    print("  (October Kimi is 100 % by definition"
          + ("; 'Kimi again' is the fair comparison for GLM)" if "Kimi again" in R else ")"))

    if new and not any(unjudged.values()):
        pool = (G | K) & confirmed
        print("\nFOUND ERRORS: found / all confirmed errors that GLM or Kimi flagged")
        show("GLM", G & pool, pool)
        show("Kimi", K & pool, pool)
        difference("GLM minus Kimi", (G & pool, pool), (K & pool, pool))
        print("  (errors that both models missed are not known, so the real recall is lower)")


documents = len({r["document"] for r in segments})
print(f"\n{documents} document{'s' * (documents > 1)}, {len(segments)} segments; bootstrap over {len(blocks)} "
      f"{'blocks of 5 minutes' if args.dataset == 'lb' else 'documents'}; harmful = "
      f"{'at least one annotator' if args.any else 'all annotators'}")
if len(d.systems) > 1:
    report("all translations: " + ", ".join(d.systems), d.systems)
for s in d.systems:
    report(s, [s])
    if s == "luxmt_de" and not new:
        print("\n  NOTE: the October campaign showed at most two translations of a segment, German was the one left "
              "out.\n  So the judged German translations are mostly those where English or French had no flag.")

both = set(old) & set(new)
if both:
    same = sum(is_harmful(old[a]) == is_harmful(new[a]) for a in both)
    pairs = [(old[a][u] == "harmful", new[a][u] == "harmful") for a in both for u in old[a] if u in new[a]]
    print("\nCONTROLS: translations judged in October and again now")
    print(f"  the same combined verdict      {same} / {len(both)}")
    if pairs:
        print(f"  the same annotator agrees      {sum(x == y for x, y in pairs)} / {len(pairs)}")
        print(f"  harmful then / now             {sum(x for x, _ in pairs)} / {sum(y for _, y in pairs)}")
