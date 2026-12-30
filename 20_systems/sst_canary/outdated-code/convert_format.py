#!/usr/bin/env python3
"""Convert simultaneous ST output (json with "segments") to jsonl of updates,
in the same format as ../nemo (outputs/earnings-25/nemo_streaming).

Usage:
    # one file to stdout
    python3 convert_format.py output_example.json > output_example.jsonl
    cat output_example.json | python3 convert_format.py > output_example.jsonl
    # many files: writes OUT_DIR/<doc>.<target_lang>.jsonl
    python3 convert_format.py -o cs output_cs/*.json

One input segment (= one update) -> one line:
    {"emission_time": sec, "start": sec, "end": sec, "text": ...,
     "unconfirmed_text": ..., "is_final": bool}

- "text" has only whole words. Canary may emit a word in pieces (" vyso" + "ce"),
  or its punctuation later. Such a word goes to the line where its last piece was
  emitted; until then, the piece is in "unconfirmed_text". The next scripts split
  every line into words separately, so a word must not continue on the next line.
- "start" is the previous emission time, "end" is the current one.
- The last segment (from finish()) has emission_ms 0 in the input. Its emission
  time is set to the end of the audio (duration_seconds).
- Special tokens such as <|endoftext|> are removed (--keep-special to keep).
- Updates with empty text are kept.
"""
import argparse
import json
import re
import sys
from pathlib import Path

# with the preceding spaces, so that "a <|endoftext|> b" becomes "a b"
SPECIAL = re.compile(r"\s*<\|[^|<>]*\|>")
# "a<|endoftext|>b" are two words: "a b"
SPECIAL_BEFORE_WORD = re.compile(r"(?:\s*<\|[^|<>]*\|>)+(?=\w)")


def remove_special(text):
    return SPECIAL.sub("", SPECIAL_BEFORE_WORD.sub(" ", text))


def whole_words(texts):
    """[(confirmed, unconfirmed)] for each text: every word is confirmed in the text with its
    last character; its earlier pieces are unconfirmed."""
    owner = [i for i, t in enumerate(texts) for _ in t]
    confirmed = [[] for _ in texts]
    unconfirmed = [""] * len(texts)
    full = "".join(texts)
    for m in re.finditer(r"\S+", full):
        first, last = owner[m.start()], owner[m.end() - 1]
        confirmed[last].append(m.group())
        end = m.start()
        for i in range(first, last):
            while owner[end] <= i:
                end += 1
            unconfirmed[i] = " " + full[m.start():end]
    return [("".join(" " + w for w in ws), u) for ws, u in zip(confirmed, unconfirmed)]


def convert(data, keep_special=False):
    segments = data["segments"]
    texts = [s["text"] if keep_special else remove_special(s["text"]) for s in segments]
    lines = []
    start = end = 0.0
    for i, (s, (text, unconfirmed)) in enumerate(zip(segments, whole_words(texts))):
        is_last = i == len(segments) - 1
        emission = s["emission_ms"] / 1000
        if is_last and emission == 0:
            emission = data["duration_seconds"]
        # updates emitted at the same moment share the same interval
        if emission > end:
            start, end = end, emission
        lines.append({
            "emission_time": emission,
            "start": start,
            "end": end,
            "text": text,
            "unconfirmed_text": unconfirmed,
            "is_final": is_last,
        })
    return lines


def dump(lines, f):
    for line in lines:
        print(json.dumps(line, ensure_ascii=False), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="*", help="input json (default: stdin)")
    p.add_argument("-o", "--output-dir", type=Path,
                   help="write <doc>.<target_lang>.jsonl files here (needed for more inputs)")
    p.add_argument("--keep-special", action="store_true",
                   help="do not remove special tokens such as <|endoftext|>")
    args = p.parse_args()

    if args.output_dir:
        if not args.input:
            p.error("--output-dir needs input files")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for path in map(Path, args.input):
            data = json.loads(path.read_text(encoding="utf-8"))
            out = args.output_dir / f"{path.stem}.{data['target_lang']}.jsonl"
            with open(out, "w", encoding="utf-8") as f:
                dump(convert(data, args.keep_special), f)
        print(f"-> {args.output_dir}: {len(args.input)} files", file=sys.stderr)
        return

    if len(args.input) > 1:
        p.error("more input files need --output-dir")
    if args.input:
        with open(args.input[0], encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    sys.stdout.reconfigure(encoding="utf-8")
    dump(convert(data, args.keep_special), sys.stdout)


if __name__ == "__main__":
    main()
