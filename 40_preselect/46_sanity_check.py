#!/usr/bin/env python3
"""Gold-free sanity checks of runs of 40_find_harmful_errors.py: flags that are wrong by construction.

    python3 46_sanity_check.py out/Kimi_cs.jsonl out/GLM_cs.jsonl out/gpt-oss-120B_cs.jsonl

  asr_flag_on_gold    a harmful error flagged in the ASR although the ASR equals the gold transcript
                      (ignoring case, punctuation and whitespace)
  noop                the span equals what it "should have said"
  source_contradicts  a translation error attributed to ASR although the ASR equals the gold transcript
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", (s or "").lower()).split())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="outputs of 40_find_harmful_errors.py")
    args = ap.parse_args()

    print(f"{'run':28} {'system':14} {'flags':>6} {'asr_flag_on_gold':>17} {'noop':>10} "
          f"{'source_contradicts':>19}")
    for path in args.files:
        c = defaultdict(Counter)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                asr_ok = (rec.get("gold_transcript") is not None
                          and norm(rec.get("asr")) == norm(rec.get("gold_transcript")))
                for t in rec.get("targets", []):
                    s = t["system"]
                    c[s]["flags"] += 1
                    if norm(t.get("span")) == norm(t.get("intended")):
                        c[s]["noop"] += 1
                    if s == rec.get("asr_system") and asr_ok:
                        c[s]["asr_flag_on_gold"] += 1
                    if (s != rec.get("asr_system") and asr_ok
                            and t.get("error_source") in ("ASR", "ASR+MT")):
                        c[s]["source_contradicts"] += 1
        for s in sorted(c):
            n = c[s]["flags"]

            def cell(k):
                return f"{c[s][k]} ({100 * c[s][k] / n:.0f}%)" if n else "-"

            print(f"{Path(path).stem:28} {s:14} {n:6} {cell('asr_flag_on_gold'):>17} "
                  f"{cell('noop'):>10} {cell('source_contradicts'):>19}")


if __name__ == "__main__":
    main()
