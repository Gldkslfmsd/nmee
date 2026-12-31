"""Shared by the scripts of this directory: which systems, which languages, reading of the files."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NMEE = HERE.parent.parent
INPUT = HERE / "input"                                   # made by 10_make_input.py, not in git
OUT = Path(os.environ.get("OUT") or HERE / "llm-outputs")
MODEL = os.environ.get("MODEL") or "kimi-k3.1-pro"
LANGS = ["cs", "pl", "fr"]                               # in this order
GOLD, TRANSLATION = "gold_transcript", "translation"     # the only two texts, and names, that the LLM sees

# The best offline system with ASR, for all languages. Chosen by WMT, not by our own evaluation: in en-cs of WMT25, its
# predecessor Shy-hunyuan-MT (7B) was 2nd in the human evaluation. In WMT26 en-cs, Qwen3.6-27B had ranks 16-21 of 30;
# EuroLLM-9B was 34th of 42 by automatic metrics in WMT25. en-pl and en-fr weren't in WMT25 and WMT26: an assumption.
# 30B rather than 7B: by the authors' own evaluation (arXiv 2611.27673).
BEST = "hy-mt3-30b"

# In the order in which they run. A system that is in several groups runs once, in the first of them.
GROUPS = {
    # 1. representative systems. Simultaneous: high latency. TODO: DOA (Qwen3-Omni), when it is finished and aligned
    "1": ["canary_{lang}", f"offline-llm-{BEST}", "sst-canary-high", "asr-high+Qwen3.5-27B", "alignatt4llm-high"],
    # 2. research questions
    # a) Nemo Qwen low / high / Qwen offline with ASR / with the gold transcript
    "2a": ["asr-low+Qwen3.5-27B", "asr-high+Qwen3.5-27B", "offline-llm-qwen3.5-27b", "offline-llm-gold+qwen3.5-27b"],
    # b) the best offline system with ASR / with the gold transcript
    "2b": [f"offline-llm-{BEST}", f"offline-llm-gold+{BEST}"],
    # 3. the others
    # c) simultaneous systems, low / high latency
    "3c": ["sst-canary-low", "sst-canary-high", "alignatt4llm-low", "alignatt4llm-high",
           "asr-low+EuroLLM-9B", "asr-high+EuroLLM-9B", "asr-low+Qwen3.5-27B", "asr-high+Qwen3.5-27B"],
    # d) the larger models offline
    "3d": ["offline-llm-qwen3.5-27b", "offline-llm-hy-mt3-30b"],
    # e) everything else
    "3e": ["offline-llm-eurollm-9b", "offline-llm-hy-mt3-7b", "offline-llm-gold+eurollm-9b",
           "offline-llm-gold+hy-mt3-7b", "offline-llm-gold+hy-mt3-30b", "offline-llm-gold+qwen3.5-27b"],
}


def runs(groups=None):
    """[(lang, system)] in the order in which they run: group after group, in each of them all languages"""
    done = []
    for name in groups or GROUPS:
        done += [(lang, s.format(lang=lang)) for lang in LANGS for s in GROUPS[name]]
    return list(dict.fromkeys(done))


def input_path(lang, system):
    return INPUT / lang / f"{system}.jsonl"


def output_path(lang, system):
    return OUT / lang / f"{system}.jsonl"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(rec):
    """The same key as in OUTPUT.done of 40_find_harmful_errors.py."""
    return f"{rec.get('document')}\t{rec.get('beg')}\t{rec.get('end')}"


def progress(lang, system):
    """(finished, all) segments of a run. A segment without a translation isn't sent to the LLM."""
    todo = {key(r) for r in read_jsonl(input_path(lang, system)) if r["text"][TRANSLATION].strip()}
    done = Path(str(output_path(lang, system)) + ".done")
    if not done.exists():
        return 0, len(todo)
    return len(todo & set(done.read_text(encoding="utf-8").splitlines())), len(todo)
