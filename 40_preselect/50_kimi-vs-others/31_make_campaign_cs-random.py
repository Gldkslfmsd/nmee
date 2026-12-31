#!/usr/bin/env python3
"""Pearmut campaign with more random en-cs segments, to continue the 100 of 04_annotate-all.

    python3 31_make_campaign_cs-random.py [--n 300]

The segments are drawn from input.cs-random.jsonl, because all the models process them anyway. They are shown as in
the first round: only the translation, the gold transcript and the audio, nothing about what the LLMs flagged.
The order is random, so the annotation can stop after any page and it is still a random sample.

Output: out/random-cs-2.json, out/random-cs-2.audio.txt = the audio clips it needs. Get them with
    rsync -avhL --files-from=out/random-cs-2.audio.txt \\
        sol2:~/work/uedin/mtm26/nmee/30_segment-align/earnings25/audio/ ../../50_to-pearmut/data/assets/earnings-25/
Save the export from Pearmut as annotations/random-cs-2.jsonl, then run
41_analyze_cs-random.py, it takes both rounds together.
"""
import argparse
import json
import random
import subprocess
import sys

import common as c

SECONDS_PER_PAGE = 90

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--user", default="condemned-gherkin-648", help="Pearmut name of the annotator (default: as in October)")
args = ap.parse_args()

if c.RANDOM2_ANNOTATIONS.exists():
    sys.exit(f"{c.RANDOM2_ANNOTATIONS.name} is already annotated, a new campaign would not belong to it")
first = {a for a, _ in c.random_verdicts(first_round=True)}
pool = {c.audio(r) for r in c.read_jsonl(c.INPUT_CS_RANDOM)} - first
# the output of the dummy backend: every segment has a target, as in the first round
records = {c.audio(r): r for r in c.read_jsonl(c.NMEE / "40_preselect/dummy.jsonl")
           if c.audio(r) in pool and any(t["system"] == "canary_cs" for t in r["targets"])}
sample = random.Random(2).sample(sorted(records), args.n)

c.OUT.mkdir(exist_ok=True)
c.write_jsonl(c.RANDOM2_INPUT, [records[a] for a in sample])
campaign = c.OUT / f"{c.RANDOM2}.json"
subprocess.run([sys.executable, "make_pearmut_campaign.py", str(c.RANDOM2_INPUT.resolve()),
                "-o", str(campaign.resolve()), "--campaign-id", c.RANDOM2, "--assets-url", "./assets/earnings-25",
                "--seconds-per-page", "0", "--lang", "cs", "--include-asr", "off", "--no-info",
                "--users", "1", "--usernames", args.user],
               cwd=c.NMEE / "50_to-pearmut", check=True)

# make_pearmut_campaign.py sorts the segments by documents: put them back in the random order, in pages of 90 s
data = json.loads(campaign.read_text(encoding="utf-8"))
items = {i["item_id"]: i for page in data["data"][0] for i in page}
pages, page, seconds = [], [], 0
for a in sample:
    r = records[a]
    page.append(items[f"{r['document']}#{a.split('.')[-2]}"])
    seconds += r["end"] - r["beg"]
    if seconds >= SECONDS_PER_PAGE:
        pages.append(page)
        page, seconds = [], 0
if page:
    pages.append(page)
data["data"] = [pages]
campaign.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
(c.OUT / f"{c.RANDOM2}.audio.txt").write_text(
    "".join(f"{records[a]['document']}/{a}\n" for a in sample), encoding="utf-8")     # for rsync --files-from
minutes = sum(records[a]["end"] - records[a]["beg"] for a in sample) / 60
print(f"{len(sample)} segments in random order, {len(pages)} pages, {minutes:.0f} min of audio -> {campaign}")
