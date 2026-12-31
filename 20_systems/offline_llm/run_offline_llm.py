#!/usr/bin/env python3
"""Translate the offline Canary ASR, or the gold transcript, sentence by sentence with an LLM (vLLM).

Input: the aligned file of stage 30 (--segments). --source says which of its texts is translated:
    canary_asr        the offline Canary ASR in sentences (default)
    gold_transcript   the gold transcript, aligned to the same sentences
The aligned file of any target language is good, these two are the same in all of them.

Writes one JSONL per document: <out dir>/<document>.<target lang>.jsonl, in the common format
(../offline_canary/README.txt), one line per input sentence, also when the translation is empty:

    {"start": sec, "end": sec, "text": " ...", "source": "the source sentence"}

So the output is already aligned to the sentences, add it in stage 30 with --align lines.

The sentences of canary_asr have some words twice (known issue of offline Canary, see its README.txt). They are
removed here by comparing with the raw ASR (--asr-dir), so that the LLM doesn't translate them.

As in ../nemo, the LLM gets the previous sentence and its translation as context: the source is
"previous current", and the answer begins with the previous translation, so the LLM continues with the
current one. The documents are translated in parallel, sentence by sentence. If the answer is empty or
endless, the sentence is translated again without the context.

Models (--model): the prompts of eurollm-9b and qwen3.5-27b are those of ../nemo, so the difference between
the two systems is only in the ASR and in the simultaneity. The prompt of hy-mt3 is from its model card.
The decoding is greedy.

Finished documents are skipped. The documents in work are locked (<output>.lock directory), so several jobs
can run at once. After a killed job, remove the *.lock directories.

Example:
    .venv/bin/python run_offline_llm.py --model eurollm-9b -t cs -o cs/EuroLLM-9B
"""
import argparse
import difflib
import json
import os
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

LANGUAGES = {"cs": "Czech", "de": "German", "en": "English", "es": "Spanish", "fr": "French",
             "hu": "Hungarian", "it": "Italian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
             "ru": "Russian", "sk": "Slovak", "uk": "Ukrainian"}

# NeMo's EuroLLMTranslatorPromptTemplate, not the chat template of the model
EUROLLM_PROMPT = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n"
    "Translate the following {src_lang} source text to {tgt_lang}. Always output text in the {tgt_lang} "
    "language:\n"
    "{src_lang}: {text}\n"
    "{tgt_lang}: <|im_end|>\n"
    "<|im_start|>assistant\n")

# ../nemo/qwen_translator.py, the prompt of NeMo@IWSLT 2026
QWEN_SYSTEM = """You are a professional machine translation assistant.
Translate the input text into the target language.
- Output only the translation.
- Do not complete or extend the text.
- The input may be incomplete; preserve incompleteness.
- Do not infer missing content.
- Stop immediately after translating.
- Preserve named entities, numbers, punctuation, and formatting."""
QWEN_USER = "Translate the following {src_lang} source text to {tgt_lang}:\n{src_lang}: {text}\n{tgt_lang}:"

HY_USER = ("Translate the following text into {tgt_lang}. Note that you should **only output the translated "
           "result without any additional explanation**:\n\n{text}")

NO_IMAGES = {"limit_mm_per_prompt": {"image": 0, "video": 0}}

MODELS = {
    "eurollm-9b": {"hf": "utter-project/EuroLLM-9B-Instruct", "raw": EUROLLM_PROMPT},
    "qwen3.5-27b": {"hf": "Qwen/Qwen3.5-27B", "system": QWEN_SYSTEM, "user": QWEN_USER,
                    "vllm": NO_IMAGES, "template": {"enable_thinking": False}},
    "hy-mt3-30b": {"hf": "tencent/Hy-MT3-30B-A3B", "user": HY_USER},
    # vLLM has no own code for this model, and the one from transformers fails with CUDA graphs
    "hy-mt3-7b": {"hf": "tencent/Hy-MT3-7B", "user": HY_USER, "vllm": {"enforce_eager": True}},
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("-t", "--target-lang", choices=sorted(LANGUAGES), required=True)
    p.add_argument("-s", "--source-lang", choices=sorted(LANGUAGES), default="en")
    p.add_argument("--source", choices=["canary_asr", "gold_transcript"], default="canary_asr",
                   help="what to translate (default: %(default)s). Use another -o for each, the names of "
                   "the output files are the same")
    p.add_argument("-o", "--output-dir", type=Path, required=True)
    p.add_argument("--segments", type=Path,
                   default=ROOT / "30_segment-align/earnings-systems/earnings.cs.jsonl",
                   help="aligned jsonl of stage 30 (default: %(default)s)")
    p.add_argument("--asr-dir", type=Path, default=ROOT / "outputs/earnings-25/canary_offline/asr",
                   help="raw offline Canary ASR, <document>.<source lang>.jsonl, used only with "
                   "--source canary_asr (default: %(default)s)")
    p.add_argument("--documents", nargs="+", help="only these documents (default: all)")
    p.add_argument("--no-context", action="store_true", help="translate every sentence alone")
    p.add_argument("--batch-docs", type=int, default=64, help="documents translated at once (default: 64)")
    p.add_argument("--max-new-tokens", type=int, default=2048, help="per sentence (default: 2048)")
    p.add_argument("--max-model-len", type=int, default=4096, help="of vLLM (default: 4096)")
    p.add_argument("--gpu-mem", type=float, default=0.85,
                   help="vLLM gpu_memory_utilization (default: 0.85)")
    p.add_argument("--vllm-kwargs", type=json.loads, default={}, metavar="JSON",
                   help="more arguments of vllm.LLM(...), e.g. '{\"tensor_parallel_size\": 2}'")
    p.add_argument("--dry-run", action="store_true",
                   help="only read the input and print an example prompt, without vLLM and GPU")
    p.add_argument("--overwrite", action="store_true", help="translate again the documents that exist")
    return p.parse_args()


# ------------------------------------------------------------------------------------------ input

def raw_asr_words(path):
    words = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            words += (r["text"] if "text" in r else r["segment"]).split()
    return words


def remove_repeated(sentences, raw):
    """Remove the words that are in the sentences, but not in the raw ASR.
    Returns (sentences, number of removed words)."""
    words = [w for s in sentences for w in s.split()]
    keep = [True] * len(words)
    for op, a, b, _, _ in difflib.SequenceMatcher(None, words, raw, autojunk=False).get_opcodes():
        if op == "delete":
            keep[a:b] = [False] * (b - a)
    clean, pos = [], 0
    for s in sentences:
        n = len(s.split())
        clean.append(" ".join(w for w, k in zip(words[pos:pos + n], keep[pos:pos + n]) if k))
        pos += n
    return clean, keep.count(False)


def read_documents(args):
    """{document: [{"start", "end", "source"}, ...]}"""
    docs = {}
    with open(args.segments, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if args.documents and r["document"] not in args.documents:
                continue
            if args.source not in r["text"]:
                sys.exit(f"a sentence of {r['document']} has no {args.source} in {args.segments}")
            docs.setdefault(r["document"], []).append(
                {"start": r["beg"], "end": r["end"], "source": " ".join(r["text"][args.source].split())})
    missing = set(args.documents or []) - set(docs)
    if missing or not docs:
        sys.exit(f"not in {args.segments}: " + (", ".join(sorted(missing)) or "no documents there"))
    log(f"{args.source}: {len(docs)} documents, {sum(map(len, docs.values()))} sentences, "
        f"{sum(not s['source'] for segs in docs.values() for s in segs)} of them empty")
    if args.source != "canary_asr":
        return docs
    removed = 0
    for doc, segs in docs.items():
        raw = raw_asr_words(args.asr_dir / f"{doc}.{args.source_lang}.jsonl")
        clean, n = remove_repeated([s["source"] for s in segs], raw)
        removed += n
        for s, text in zip(segs, clean):
            s["source"] = text
    log(f"{removed} repeated words removed from the ASR")
    return docs


# ------------------------------------------------------------------------------------------ translation

class Translator:
    def __init__(self, args):
        self.args = args
        self.model = MODELS[args.model]
        self.languages = {"src_lang": LANGUAGES[args.source_lang], "tgt_lang": LANGUAGES[args.target_lang]}
        self.retried = self.failed = 0
        self.load()

    def load(self):
        # as in ../nemo/utils.py: the engine in this process, no plugins, ninja from the venv
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_PLUGINS", "")
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.llm = LLM(**{"model": self.model["hf"], "dtype": "auto", "seed": 42,
                          "max_model_len": self.args.max_model_len, "max_num_seqs": self.args.batch_docs,
                          "gpu_memory_utilization": self.args.gpu_mem,
                          **self.model.get("vllm", {}), **self.args.vllm_kwargs})
        self.tokenizer = self.llm.get_tokenizer()

    def prompt(self, source, context=None):
        """context: (previous source, its translation)"""
        text = f"{context[0]} {source}" if context else source
        if "raw" in self.model:
            prompt = self.model["raw"].format(text=text, **self.languages)
        else:
            chat = [{"role": "user", "content": self.model["user"].format(text=text, **self.languages)}]
            if "system" in self.model:
                chat.insert(0, {"role": "system", "content": self.model["system"]})
            prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                        **self.model.get("template", {}))
        return prompt + (context[1] if context else "")

    def tokens(self, prompt):
        # a chat template adds the special tokens at the beginning by itself
        return {"prompt_token_ids": self.tokenizer.encode(prompt, add_special_tokens="raw" in self.model)}

    def generate(self, prompts, **sampling):
        """The answers, None for those that are empty or endless."""
        params = self.SamplingParams(temperature=0.0, max_tokens=self.args.max_new_tokens, stop=["\n"],
                                     **sampling)
        outputs = self.llm.generate([self.tokens(p) for p in prompts], params, use_tqdm=False)
        answers = [o.outputs[0] for o in outputs]
        return [" ".join(a.text.split()) if a.finish_reason != "length" and a.text.strip() else None
                for a in answers]

    def translate(self, items):
        """items: [(source, context or None)] -> translations"""
        out = [""] * len(items)
        todo = [i for i, (source, _) in enumerate(items) if source]
        if not todo:
            return out
        for i, text in zip(todo, self.generate([self.prompt(*items[i]) for i in todo])):
            out[i] = text
        again = [i for i in todo if out[i] is None]
        if again:
            self.retried += len(again)
            answers = self.generate([self.prompt(items[i][0]) for i in again], repetition_penalty=1.05)
            for i, text in zip(again, answers):
                if text is None:
                    self.failed += 1
                    log(f"ERROR: no translation of {items[i][0]!r}")
                out[i] = text or ""
        return out

    def translate_documents(self, docs):
        """docs: {document: segments}. Adds "text" to the segments. The k-th sentences of all the documents
        are translated at once, because the context needs the translation of the previous one."""
        for k in range(max(map(len, docs.values()))):
            segs = [d for d in docs.values() if k < len(d)]
            items = []
            for d in segs:
                previous = d[k - 1] if k and not self.args.no_context else None
                has_context = previous and previous["source"] and previous["text"]
                items.append((d[k]["source"], (previous["source"], previous["text"].strip())
                              if has_context else None))
            for d, text in zip(segs, self.translate(items)):
                d[k]["text"] = " " + text if text else ""


# ------------------------------------------------------------------------------------------ output

def lock(path):
    """mkdir is atomic, so only one job gets it."""
    d = path.with_name(path.name + ".lock")
    try:
        d.mkdir()
    except FileExistsError:
        return False
    (d / "owner").write_text(f"{socket.gethostname()} pid {os.getpid()}\n")
    return True


def unlock(path):
    d = path.with_name(path.name + ".lock")
    (d / "owner").unlink(missing_ok=True)
    d.rmdir()


def write_jsonl(segs, path):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps({k: s[k] for k in ("start", "end", "text", "source")},
                               ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    args = parse_args()
    docs = read_documents(args)
    if args.dry_run:
        class Dry(Translator):
            def load(self):
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(self.model["hf"])
        segs = next(iter(docs.values()))
        print(Dry(args).prompt(segs[1]["source"], (segs[0]["source"], "<THE PREVIOUS TRANSLATION>")))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    translator = None
    todo = list(docs)
    while todo:
        batch = {}
        while todo and len(batch) < args.batch_docs:
            doc = todo.pop(0)
            out = args.output_dir / f"{doc}.{args.target_lang}.jsonl"
            # exists: another job may have finished it before we took the lock, so check it again
            if out.exists() and not args.overwrite:
                log(f"skip, exists: {out}")
            elif not lock(out):
                log(f"skip, locked by another job: {out}")
            elif out.exists() and not args.overwrite:
                unlock(out)
            else:
                batch[doc] = out
        if not batch:
            continue
        try:
            translator = translator or Translator(args)
            begin = time.time()
            translator.translate_documents({d: docs[d] for d in batch})
            for doc, out in batch.items():
                write_jsonl(docs[doc], out)
        finally:
            for out in batch.values():
                unlock(out)
        n = sum(len(docs[d]) for d in batch)
        log(f"{args.output_dir}: {len(batch)} documents, {n} sentences in {time.time() - begin:.0f} s, "
            f"{len(todo)} documents left")
    if translator:
        log(f"translated again without context: {translator.retried}, without translation: "
            f"{translator.failed}")


if __name__ == "__main__":
    main()
