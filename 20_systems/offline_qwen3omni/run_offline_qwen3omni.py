#!/usr/bin/env python3
"""Offline speech translation with Qwen3-Omni (vLLM), segment by segment, directly from the audio.

Segmentation: the sentences of stage 30 (--segments), made from the offline Canary ASR by
../../30_segment-align/10_asr_sentences.py: Moses sentence splitter, the gaps between the sentences are
halved, sentences under 1 s are merged. Only their times are used here, not the text. Qwen recommends no
segmentation of long audio, see README.txt.

As in ../offline_llm, the model gets the previous segment and its translation as context: the audio is the
previous and the current segment in one piece, and the answer begins with the previous translation, so the
model continues with the current one. The documents are translated in parallel, segment by segment. If the
answer is empty or endless, the segment is translated again without the context.

The prompt is the one from the speech translation cookbook of Qwen3-Omni, without a system prompt, and the
decoding is greedy, as the model card says.

Writes one JSONL per document: <out dir>/<document>.<target lang>.jsonl, in the common format
(../offline_canary/README.txt), one line per segment, also when the translation is empty:

    {"start": sec, "end": sec, "text": " ..."}

So the output is already aligned to the sentences, add it in stage 30 with --align lines.

Finished documents are skipped. The documents in work are locked (<output>.lock directory), so several jobs
can run at once. After a killed job, remove the *.lock directories.

Example:
    ../offline_llm/.venv/bin/python run_offline_qwen3omni.py -t cs -o cs
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "offline_llm"))
from run_offline_llm import LANGUAGES, lock, log, unlock  # noqa: E402

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
SAMPLE_RATE = 16000

# the chat template of the model for one audio and one text, without a system prompt
PROMPT = ("<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
          "Listen to the provided {src_lang} speech and produce a translation in {tgt_lang} text.<|im_end|>\n"
          "<|im_start|>assistant\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-t", "--target-lang", choices=sorted(LANGUAGES), required=True)
    p.add_argument("-s", "--source-lang", choices=sorted(LANGUAGES), default="en")
    p.add_argument("-o", "--output-dir", type=Path, required=True)
    p.add_argument("--segments", type=Path,
                   default=ROOT / "30_segment-align/earnings-systems/earnings.cs.jsonl",
                   help="aligned jsonl of stage 30, any target language (default: %(default)s)")
    p.add_argument("--audio-dir", type=Path, default=ROOT / "earnings-25/testset-segmented/audio",
                   help="<document>.mp3 (default: %(default)s)")
    p.add_argument("--documents", nargs="+", help="only these documents (default: all)")
    p.add_argument("--model-path", default=MODEL, help="local directory or HuggingFace name")
    p.add_argument("--no-context", action="store_true", help="translate every segment alone")
    p.add_argument("--batch-docs", type=int, default=64, help="documents translated at once (default: 64)")
    p.add_argument("--max-new-tokens", type=int, default=2048, help="per segment (default: 2048)")
    p.add_argument("--max-model-len", type=int, default=8192, help="of vLLM (default: 8192)")
    p.add_argument("--gpu-mem", type=float, default=0.85,
                   help="vLLM gpu_memory_utilization (default: 0.85)")
    p.add_argument("--vllm-kwargs", type=json.loads, default={}, metavar="JSON",
                   help="more arguments of vllm.LLM(...), e.g. '{\"tensor_parallel_size\": 2}'")
    p.add_argument("--overwrite", action="store_true", help="translate again the documents that exist")
    return p.parse_args()


def read_segments(args):
    """{document: [{"start", "end"}, ...]}"""
    docs = {}
    with open(args.segments, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not args.documents or r["document"] in args.documents:
                docs.setdefault(r["document"], []).append({"start": r["beg"], "end": r["end"]})
    missing = set(args.documents or []) - set(docs)
    if missing or not docs:
        sys.exit(f"not in {args.segments}: " + (", ".join(sorted(missing)) or "no documents there"))
    missing = [d for d in docs if not (args.audio_dir / f"{d}.mp3").exists()]
    if missing:
        sys.exit(f"no audio in {args.audio_dir}: " + ", ".join(missing))
    log(f"{len(docs)} documents, {sum(map(len, docs.values()))} segments")
    return docs


def load_audio(path):
    """float32 mono, 16 kHz"""
    import soundfile
    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        import soxr
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    return audio


def cut(audio, start, end):
    return audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]


class Translator:
    def __init__(self, args):
        # as in ../offline_llm: the engine in this process, no plugins, ninja from the venv
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_PLUGINS", "")
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        from vllm import LLM, SamplingParams
        self.args = args
        self.SamplingParams = SamplingParams
        self.prompt = PROMPT.format(src_lang=LANGUAGES[args.source_lang], tgt_lang=LANGUAGES[args.target_lang])
        self.retried = self.failed = 0
        # only the text part of the model (thinker) is loaded; no images, so no vision encoder
        self.llm = LLM(**{"model": args.model_path, "dtype": "auto", "seed": 42,
                          "max_model_len": args.max_model_len, "max_num_seqs": args.batch_docs,
                          "gpu_memory_utilization": args.gpu_mem,
                          "limit_mm_per_prompt": {"audio": 1, "image": 0, "video": 0},
                          "mm_processor_cache_gb": 0, **args.vllm_kwargs})

    def generate(self, items, **sampling):
        """items: [(audio, the beginning of the answer)]. The rest of the answers, None for those that are
        empty or endless."""
        params = self.SamplingParams(temperature=0.0, max_tokens=self.args.max_new_tokens, **sampling)
        prompts = [{"prompt": self.prompt + prefix, "multi_modal_data": {"audio": (clip, SAMPLE_RATE)}}
                   for clip, prefix in items]
        answers = [o.outputs[0] for o in self.llm.generate(prompts, params, use_tqdm=False)]
        return [" ".join(a.text.split()) if a.finish_reason != "length" and a.text.strip() else None
                for a in answers]

    def translate(self, docs):
        """docs: {document: segments}. Adds "text" to the segments. The k-th segments of all the documents
        are translated at once, because the context needs the translation of the previous one."""
        audio = {}
        for doc, segs in docs.items():
            audio[doc] = load_audio(self.args.audio_dir / f"{doc}.mp3")
            for s in segs:
                if len(cut(audio[doc], s["start"], s["end"])) < SAMPLE_RATE // 10:
                    sys.exit(f"{doc}: no audio at {s['start']}-{s['end']} s, it has "
                             f"{len(audio[doc]) / SAMPLE_RATE:.2f} s")
        for k in range(max(map(len, docs.values()))):
            now = [d for d, segs in docs.items() if k < len(segs)]
            items = []
            for d in now:
                previous = docs[d][k - 1] if k and not self.args.no_context else None
                if previous and previous["text"]:
                    items.append((cut(audio[d], previous["start"], docs[d][k]["end"]), previous["text"].strip()))
                else:
                    items.append((cut(audio[d], docs[d][k]["start"], docs[d][k]["end"]), ""))
            texts = self.generate(items)
            again = [i for i, t in enumerate(texts) if t is None]
            if again:
                self.retried += len(again)
                alone = [(cut(audio[now[i]], docs[now[i]][k]["start"], docs[now[i]][k]["end"]), "") for i in again]
                for i, t in zip(again, self.generate(alone, repetition_penalty=1.05)):
                    texts[i] = t
                    if t is None:
                        self.failed += 1
                        s = docs[now[i]][k]
                        log(f"ERROR: no translation of {now[i]}, {s['start']}-{s['end']} s")
            for d, t in zip(now, texts):
                docs[d][k]["text"] = " " + t if t else ""


def write_jsonl(segs, path):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    args = parse_args()
    docs = read_segments(args)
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
            translator.translate({d: docs[d] for d in batch})
            for doc, out in batch.items():
                write_jsonl(docs[doc], out)
        finally:
            for out in batch.values():
                unlock(out)
        n = sum(len(docs[d]) for d in batch)
        log(f"{args.output_dir}: {len(batch)} documents, {n} segments in {time.time() - begin:.0f} s, "
            f"{len(todo)} documents left")
    if translator:
        log(f"translated again without context: {translator.retried}, without translation: {translator.failed}")


if __name__ == "__main__":
    main()
