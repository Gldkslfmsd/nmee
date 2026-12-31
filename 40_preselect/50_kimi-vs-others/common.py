"""Shared by the scripts of this directory: datasets, loading of the LLM flags and of the human verdicts.

A "unit" is one translation of one segment: (audio name, system).
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NMEE = HERE.parent.parent
OUT = Path(os.environ.get("OUT") or HERE / "out")
INPUT_PL = HERE / "input.pl.jsonl"
INPUT_CS_RANDOM = HERE / "input.cs-random.jsonl"
KIMI_CS = NMEE / "40_preselect/out/Kimi_cs.jsonl"                   # the October run, all of earnings-25
RANDOM = NMEE / "60_annotations/early-experiments/04_annotate-all"  # 100 random en-cs segments, all annotated
NEW_ANNOTATIONS = HERE / "annotations"                             # put the exports from Pearmut here
RANDOM2 = "random-cs-2"                                            # more of them, by 31_make_campaign_cs-random.py
RANDOM2_INPUT = OUT / f"campaign-input.{RANDOM2}.jsonl"
RANDOM2_ANNOTATIONS = NEW_ANNOTATIONS / f"{RANDOM2}.jsonl"


class Dataset:
    def __init__(self, name, systems, segments, kimi, glm, kimi_again, old_campaign, old_annotations,
                 campaign, make_campaign, users):
        self.name = name
        self.systems = systems                      # the translations, without the ASR
        self.segments_path = segments
        self.kimi, self.glm, self.kimi_again = kimi, glm, kimi_again
        self.old_campaign, self.old_annotations = old_campaign, old_annotations
        self.campaign = campaign                    # name of the new campaign, made by 30_make_campaign.py
        self.make_campaign = make_campaign          # options of make_pearmut_campaign.py, as in October
        self.users = users
        self.campaign_input = OUT / f"campaign-input.{name}.jsonl"

    def segments(self):
        """The segments that the annotators went through (in what Kimi flagged)."""
        segs = read_jsonl(self.segments_path)
        if self.name == "lb":
            # one annotator, in time order, stopped in the middle of the first document
            judged = {a for a, _ in self.old_verdicts(with_asr=True)}
            last = {}
            for r in segs:
                if audio(r) in judged:
                    last[r["document"]] = max(last.get(r["document"], 0), r["beg"])
            segs = [r for r in segs if r["beg"] <= last.get(r["document"], -1)]
        return segs

    def block(self, rec):
        """The unit of the bootstrap: a document; for lb, with only one document, 5 minutes of it."""
        return (rec["document"], int(rec["beg"] // 300)) if self.name == "lb" else rec["document"]

    def old_verdicts(self, with_asr=False):
        systems = self.systems + (["luxasr", "canary_asr"] if with_asr else [])
        return verdicts(self.old_annotations, self.old_campaign, systems)

    def new_annotations(self):
        return sorted(NEW_ANNOTATIONS.glob(f"{self.campaign}*.jsonl"))

    def new_verdicts(self):
        files = self.new_annotations()
        return verdicts(files, self.campaign_input, self.systems) if files else {}


_LB = NMEE / "40_preselect/out-lb"
DATASETS = {
    "pl": Dataset(
        "pl", ["canary_pl"], segments=INPUT_PL,
        kimi=NMEE / "40_preselect/out/Kimi_pl.jsonl",
        glm=OUT / "GLM_pl.jsonl", kimi_again=OUT / "Kimi_pl.jsonl",
        old_campaign=NMEE / "50_to-pearmut/10_earnings-kimi-13.10./inputs-pl/doc-order.part1.jsonl",
        old_annotations=[NMEE / "60_annotations/10_earnings-13.10./annotations/earnings-kimi-pl-13.10.p1.jsonl"],
        campaign="earnings-glm-pl",
        make_campaign=["--assets-url", "./assets/earnings-25/", "--seconds-per-page", "90", "--lang", "pl"],
        users=["mighty-evolution-129", "smelly-poker-086"]),
    "lb": Dataset(
        "lb", ["luxmt_en", "luxmt_fr", "luxmt_de"],
        segments=NMEE / "30_segment-align/luxparl-segmented/luxparl-merged.jsonl",
        kimi=_LB / "Kimi_en+de+fr.jsonl", glm=_LB / "GLM_en+de+fr.jsonl", kimi_again=None,
        old_campaign=_LB / "Kimi_en+de+fr.jsonl",
        old_annotations=[NMEE / "60_annotations/20_lb/annotations/luxparl-Kimi_en,de,fr-14.10..jsonl"],
        campaign="luxparl-glm-lb",
        make_campaign=["--assets-url", "./assets/luxparl/", "--seconds-per-page", "40", "--lang", "en,de,fr"],
        users=["nr"]),
}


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


def flagged(recs, systems):
    """The units with a flagged span."""
    return {(audio(r), t["system"]) for r in recs for t in r["targets"]
            if t["system"] in systems and t.get("span")}


def missing(run, segments):
    """Segments that the run didn't finish (all of them if there is no .done file)."""
    path = Path(str(run) + ".done")
    if not path.exists():
        return list(segments)
    done = set(path.read_text(encoding="utf-8").splitlines())
    return [r for r in segments if done_key(r) not in done]


def verdicts(pearmut, campaign_input, systems):
    """{unit: {annotator: "harmful" | "no_harm" | "undecidable"}}"""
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
            if t["system"] not in systems:
                continue
            for user, g in r["gold_by_annotator"].items():
                if g["gold_annotation_details"][i] is not None:
                    res[audio(r), t["system"]][user] = g["gold_annotation_details"][i]
    return dict(res)


def random_verdicts(first_round=False):
    """The random en-cs segments. Not preselected by any LLM, so they show also what the LLMs miss.
    first_round: only the 100 of October, without those of 31_make_campaign_cs-random.py"""
    res = verdicts([RANDOM / "data/annotations/dummy_cs.jsonl"], RANDOM / "head-100-dummy.jsonl", ["canary_cs"])
    if not first_round and RANDOM2_ANNOTATIONS.exists():
        res.update(verdicts([RANDOM2_ANNOTATIONS], RANDOM2_INPUT, ["canary_cs"]))
    return res


def harmful(v):
    """Confirmed by all annotators who saw it, as in 30_eval.sh. Undecidable is not harmful."""
    return all(x == "harmful" for x in v.values())
