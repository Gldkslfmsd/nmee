#!/usr/bin/env python3
"""Do the LLMs detect harm better than chance? On random en-cs segments, all of them annotated:
the 100 of October, and those of 31_make_campaign_cs-random.py if they are in annotations/.

    python3 41_analyze_cs-random.py [--undecidable no|harmful|skip]

Nobody preselected these segments, so this is the only data that shows also what the LLMs miss.
Reads the October runs in ../out/ and everything in out/*_cs-random.jsonl.

p         Fisher's exact test, one-sided: does the LLM flag harmful translations more often than the others?
p Holm    corrected for the number of models
vs. Kimi  harmful translations found only by the model : only by Kimi, and the exact McNemar test (two-sided)
Intervals are 95 % (Wilson).
"""
import argparse
from math import comb, sqrt

import common as c

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--undecidable", choices=["no", "harmful", "skip"], default="no",
                help="count undecidable as not harmful (default, as everywhere), as harmful, or leave it out")
args = ap.parse_args()

gold = {}
for (a, _), v in c.random_verdicts().items():
    (verdict,) = v.values()                                          # one annotator
    if verdict == "undecidable" and args.undecidable == "skip":
        continue
    gold[a] = verdict == "harmful" or (verdict == "undecidable" and args.undecidable == "harmful")
records = [r for r in c.read_jsonl(c.INPUT_CS_RANDOM) if c.audio(r) in gold]

paths = {"Kimi": c.KIMI_CS, "Gemma4": c.KIMI_CS.with_name("Gemma4_cs.jsonl")}
for p in sorted(c.OUT.glob("*_cs-random.jsonl")):
    name = p.name[:-len("_cs-random.jsonl")]
    paths[name + " again" if name in paths else name] = p


def fisher(tp, fp, fn, tn):
    """P(at least tp harmful among the flagged), if the flags were random."""
    n, h, f = tp + fp + fn + tn, tp + fn, tp + fp
    return sum(comb(h, k) * comb(n - h, f - k) for k in range(tp, min(h, f) + 1)) / comb(n, f)


def mcnemar(b, k):
    n = b + k
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, k) + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if not n:
        return "-"
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f"{k}/{n} = {100 * p:.0f} % ({100 * max(0, m - h):.0f}-{100 * min(1, m + h):.0f})"


rows, found = [], {}
for name, path in paths.items():
    left = {c.audio(r) for r in c.missing(path, records)}
    seen = {a: h for a, h in gold.items() if a not in left}
    if len(left) > 0.05 * len(gold):
        print(f"WARNING: {name}: {len(left)} of {len(gold)} segments not finished, left out")
        continue
    flags = {a for a, _ in c.flagged(c.read_jsonl(path), ["canary_cs"])} & set(seen)
    H = {a for a, h in seen.items() if h}
    tp, fp = len(flags & H), len(flags - H)
    fn, tn = len(H - flags), len(seen) - len(H | flags)
    found[name] = (flags & H, H)
    rows.append((name, len(seen), tp, fp, fn, tn, fisher(tp, fp, fn, tn)))

# Holm: "Kimi again" is counted as one more model
holm, worst = {}, 0
for i, r in enumerate(sorted(rows, key=lambda r: r[-1])):
    worst = max(worst, min(1.0, r[-1] * (len(rows) - i)))
    holm[r[0]] = worst

print(f"{len(gold)} random segments, {sum(gold.values())} harmful translations; undecidable: "
      f"{ {'no': 'not harmful', 'harmful': 'harmful', 'skip': 'left out'}[args.undecidable] }\n")
W = max(16, *(len(r[0]) for r in rows))
print(f"{'':{W}} {'n':>4} {'found harm (recall)':24} {'precision':24} {'false alarms':22} {'p':>7} {'p Holm':>7}  vs. Kimi")
for name, n, tp, fp, fn, tn, p in rows:
    versus = ""
    if name != "Kimi" and "Kimi" in found:
        (x, hx), (k, hk) = found[name], found["Kimi"]
        b, d = len((x - k) & hk), len((k - x) & hx)
        versus = f"{b}:{d}, p = {mcnemar(b, d):.2f}"
    print(f"{name:{W}} {n:4} {wilson(tp, tp + fn):24} {wilson(tp, tp + fp):24} {wilson(fp, fp + tn):22} "
          f"{p:7.4f} {holm[name]:7.4f}  {versus}")

n, h = len(gold), sum(gold.values())
print("\nHow many of the harmful translations must a model find for p < 0.05, without / with Holm "
      f"for {len(rows)} models:")
for f in (5, 8, 10, 15, 20, 30):
    need = [next((k for k in range(min(h, f) + 1) if fisher(k, f - k, h - k, n - h - f + k) < a), None)
            for a in (0.05, 0.05 / len(rows))]
    print(f"  {f:3} flags: {need[0]} / {need[1]} of {h}")
if len(paths) == 2:
    print("\nno other models yet, run ./20_run.sh cs-random")
