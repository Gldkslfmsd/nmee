"""Shared by the scripts of this directory: paths, loading of the LLM flags and of the human verdicts."""
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NMEE = HERE.parent.parent
SYSTEM = "canary_pl"

ALL_SEGMENTS = NMEE / "30_segment-align/canary-skimmed.jsonl"      # the input of the October Kimi run
KIMI = NMEE / "40_preselect/out/Kimi_pl.jsonl"                     # the October Kimi run
OLD_CAMPAIGN = NMEE / "50_to-pearmut/10_earnings-kimi-13.10./inputs-pl/doc-order.part1.jsonl"
OLD_ANNOTATIONS = [NMEE / "60_annotations/10_earnings-13.10./annotations/earnings-kimi-pl-13.10.p1.jsonl"]

INPUT = HERE / "input.pl.jsonl"
OUT = Path(os.environ.get("OUT") or HERE / "out")
CAMPAIGN_INPUT = OUT / "campaign-input.jsonl"
NEW_ANNOTATIONS = HERE / "annotations"                             # put the export from Pearmut here


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def audio(rec):
    return os.path.basename(rec["audio"])


def done_key(rec):
    """The same key as in OUTPUT.done of 40_find_harmful_errors.py."""
    return f"{rec.get('document')}\t{rec.get('beg')}\t{rec.get('end')}"


def flagged(recs, system=SYSTEM):
    """Audio names of the segments with a flagged span in the system."""
    return {audio(r) for r in recs for t in r["targets"] if t["system"] == system and t.get("span")}


def missing(run, segments):
    """Segments that the run didn't finish (all of them if there is no .done file)."""
    path = Path(str(run) + ".done")
    if not path.exists():
        return list(segments)
    done = set(path.read_text(encoding="utf-8").splitlines())
    return [r for r in segments if done_key(r) not in done]


def verdicts(pearmut, campaign_input, system=SYSTEM):
    """{audio name: {annotator: "harmful" | "no_harm" | "undecidable"}} for one system."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "gold.jsonl"
        p = subprocess.run([sys.executable, str(NMEE / "60_annotations/pearmut_to_jsonl.py"),
                            "--pearmut", *map(str, pearmut), "--input", str(campaign_input), "-o", str(out)],
                           capture_output=True, text=True)
        if p.returncode:
            sys.exit(p.stderr)
        recs = read_jsonl(out)
    res = defaultdict(dict)
    for r in recs:
        for i, t in enumerate(r["targets"]):
            if t["system"] != system:
                continue
            for user, g in r["gold_by_annotator"].items():
                if g["gold_annotation_details"][i] is not None:
                    res[audio(r)][user] = g["gold_annotation_details"][i]
    return dict(res)


def old_verdicts():
    return verdicts(OLD_ANNOTATIONS, OLD_CAMPAIGN)


def harmful(v):
    """Confirmed by all annotators who saw it, as in 30_eval.sh. Undecidable is not harmful."""
    return all(x == "harmful" for x in v.values())
