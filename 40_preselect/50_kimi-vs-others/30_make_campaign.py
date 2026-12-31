#!/usr/bin/env python3
"""Pearmut campaign with the flagged translations that nobody has judged yet.

    python3 30_make_campaign.py pl|lb [--controls 20] [--users NAME ...]

The annotators of October saw only what Kimi flagged. Without judging the rest, the precision of GLM would
be computed only on segments that Kimi flagged too, and would look better than it is.
In lb, some German translations flagged by Kimi are not judged either: the October campaign showed at most two
translations of a segment. They are included as well.

--controls: this many already judged translations (flagged by both models) are mixed in, to check that the
annotators decide as in October. Their October verdicts are kept for the precision. 0 = none.
Segments where only the ASR was flagged are left out, only the translations are evaluated.
"""
import argparse
import random
import subprocess
import sys

import common as c

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dataset", choices=c.DATASETS)
ap.add_argument("--controls", type=int, default=20)
ap.add_argument("--users", nargs="+", help="Pearmut names of the annotators (default: those of October)")
args = ap.parse_args()
d = c.DATASETS[args.dataset]
users = args.users or d.users

if d.new_annotations():
    sys.exit(f"{d.campaign} is already annotated, a new campaign would not belong to these annotations")
segments = d.segments()
left = c.missing(d.glm, segments)
if left:
    sys.exit(f"GLM didn't finish {len(left)} segments, run ./20_run.sh pl first")

names = {c.audio(r) for r in segments}
runs = {name: [r for r in c.read_jsonl(path) if c.audio(r) in names]
        for name, path in (("GLM", d.glm), ("Kimi", d.kimi))}
G, K = (c.flagged(runs[m], d.systems) for m in ("GLM", "Kimi"))
gold = d.old_verdicts()
new = (G | K) - set(gold)
judged = sorted(G & K & set(gold))
controls = set(random.Random(1).sample(judged, min(args.controls, len(judged))))

print(f"{len(new | controls)} translations: {len(new)} without a verdict (flagged only by GLM: {len(new - K)}, "
      f"only by Kimi: {len(new - G)}, by both: {len(new & G & K)}) + {len(controls)} controls", flush=True)
for s in d.systems:
    print(f"  {s}: {sum(u[1] == s for u in new)} + {sum(u[1] == s for u in controls)}", flush=True)
if not new:
    sys.exit("nothing new to annotate")

# One record per segment. A translation comes with the flags of GLM, or of Kimi if GLM didn't flag it.
records = {}
for name, others in (("GLM", set()), ("Kimi", G)):
    for r in runs[name]:
        targets = [t for t in r["targets"] if t.get("span") and (c.audio(r), t["system"]) in (new | controls) - others]
        if not targets:
            continue
        if c.audio(r) in records:
            records[c.audio(r)]["targets"] += targets
        else:
            asr = [t for t in r["targets"] if t["system"] == r.get("asr_system")]
            records[c.audio(r)] = {**r, "targets": asr + targets}
c.OUT.mkdir(exist_ok=True)
c.write_jsonl(d.campaign_input, [records[c.audio(r)] for r in segments if c.audio(r) in records])

subprocess.run([sys.executable, "make_pearmut_campaign.py", str(d.campaign_input.resolve()),
                "-o", str((c.OUT / f"{d.campaign}.json").resolve()), "--campaign-id", d.campaign,
                *d.make_campaign, "--include-asr", "if_flagged", "--max-systems", "0",
                "--users", str(len(users)), "--usernames", *users],
               cwd=c.NMEE / "50_to-pearmut", check=True)
