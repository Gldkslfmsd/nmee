#!/usr/bin/env python3
"""Pearmut campaign with the translations that GLM flagged and nobody has judged yet.

    python3 30_make_campaign.py [--controls 20] [--users mighty-evolution-129 smelly-poker-086]

The annotators of October saw only what Kimi flagged. Without judging the rest, the precision of GLM would
be computed only on segments that Kimi flagged too, and would look better than it is.

--controls: this many already judged translations (flagged by both models) are mixed in, to check that the
annotators decide as in October. Their October verdicts are kept for the precision. 0 = none.
Segments where GLM flagged only the ASR are left out, only the translations are evaluated.
"""
import argparse
import random
import subprocess
import sys

import common as c

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--controls", type=int, default=20)
ap.add_argument("--users", nargs="+", default=["mighty-evolution-129", "smelly-poker-086"],
                help="Pearmut names of the annotators (default: the two of October)")
args = ap.parse_args()

left = c.missing(c.OUT / "GLM_pl.jsonl", c.read_jsonl(c.INPUT))
if left:
    sys.exit(f"GLM didn't finish {len(left)} segments, run ./20_run.sh GLM first")

glm = c.read_jsonl(c.OUT / "GLM_pl.jsonl")
gold = c.old_verdicts()
flags = c.flagged(glm)
new = flags - set(gold)
judged = sorted(flags & set(gold))
controls = set(random.Random(1).sample(judged, min(args.controls, len(judged))))

c.write_jsonl(c.CAMPAIGN_INPUT, [r for r in glm if c.audio(r) in new | controls])
print(f"GLM flagged {len(flags)} translations: {len(judged)} already judged, {len(new)} new; "
      f"campaign: {len(new)} new + {len(controls)} controls", flush=True)
if not new:
    sys.exit("nothing new to annotate")

name = "earnings-glm-pl"
subprocess.run([sys.executable, "make_pearmut_campaign.py", str(c.CAMPAIGN_INPUT.resolve()),
                "-o", str((c.OUT / f"{name}.json").resolve()), "--campaign-id", name,
                "--assets-url", "./assets/earnings-25/", "--seconds-per-page", "90", "--lang", "pl",
                "--include-asr", "if_flagged", "--users", str(len(args.users)), "--usernames", *args.users],
               cwd=c.NMEE / "50_to-pearmut", check=True)
