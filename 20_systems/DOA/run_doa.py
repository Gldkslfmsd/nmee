#!/usr/bin/env python3
"""Simultaneous speech translation with DOA (Papi and Bentivogli, EMNLP 2026) over one or more audio files.

DOA is the decoder-only attention policy for SpeechLLMs, it is in the simulstream package. The models are
Phi-4-Multimodal (--model phi4, default) and Qwen3-Omni (--model qwen3-omni).

Writes one JSONL per input file: <out dir>/<input stem>.<target lang>.jsonl, in the common format
(../offline_canary/README.txt), one line per update:

    {"emission_time": sec, "start": sec, "end": sec, "text": ..., "unconfirmed_text": ..., "is_final": bool}

"text" has whole words only and starts with a space; see output_lines().

The emission time is computation-unaware: it is the audio time received so far.

All settings are those of the final results in the paper (Appendix B), see model_config().

Several jobs can run over the same files: each output is locked (<output>.lock directory) and finished
outputs are skipped. If a file fails, the error is printed, its lock stays, so that other jobs don't try
it again, and the job goes on with the next file. After a failure or a killed job, remove the *.lock
directory before running again.

Known bugs of simulstream are worked around here, see fix_known_bugs() and model_config().

Example:
    .venv-phi4/bin/python run_doa.py -t cs -o cs-high --cutoff-frames 25 \\
        ../../earnings-25/testset-segmented/audio/*.mp3
"""
import argparse
import contextlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

SAMPLE_RATE = 16000

# After some errors of the GPU, all the next files fail.
MAX_FAILED_IN_ROW = 3

END_TOKENS = ["<|end|>", "<|endoftext|>", "<|im_end|>"]  # of Phi-4 and Qwen3-Omni

PROCESSORS = "simulstream.server.speech_processors."

QWEN_PROMPT = (
    "You are a professional {src_lang}-to-{tgt_lang} translator. Your goal is to accurately convey the "
    "meaning and nuances of the original {src_lang} speech while adhering to {tgt_lang} grammar, "
    "vocabulary, and cultural sensitivities. Use precise terminology and a tone appropriate for academic "
    "or instructional materials. Produce only the {tgt_lang} translation, without any additional "
    "explanations or commentary. Please translate the provided {src_lang} speech into {tgt_lang}:")

MODELS = {
    "phi4": {
        "type": PROCESSORS + "phi4multimodal_doa.Phi4MultimodalDOA",
        "hf_model_name": "microsoft/Phi-4-multimodal-instruct",
        "prompt": "Translate the audio to {tgt_lang}:",
        "audio_history_max_duration": 120,
        "audio_subsampling_factor": 1280,  # samples in one audio frame, 80 ms
    },
    "qwen3-omni": {
        "type": PROCESSORS + "qwenomni_doa.Qwen3OmniDOA",
        "hf_model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "prompt": QWEN_PROMPT,
        "audio_history_max_duration": 90,
        "audio_subsampling_factor": 1230,  # 13 frames per second. simulstream has 640, that's wrong
    },
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="input audio file(s)")
    p.add_argument("-o", "--output-dir", type=Path, default=Path("."),
                   help="directory for the .jsonl outputs (default: cwd)")
    p.add_argument("-s", "--source-lang", default="en", help="source language code (default: en)")
    p.add_argument("-t", "--target-lang", required=True, help="target language code, one per run")
    p.add_argument("--model", choices=list(MODELS), default="phi4", help="default: phi4")
    p.add_argument("--model-path", help="local directory or another HuggingFace name of the model")
    p.add_argument("--cutoff-frames", type=int, default=25,
                   help="don't emit words aligned to the last N audio frames. The paper has 5 for low, 15 "
                        "for medium and 25 for high latency (default: 25)")
    p.add_argument("--chunk-size", type=float, default=1.0,
                   help="audio received per update, in seconds (default: 1)")
    p.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    p.add_argument("--no-lock", action="store_true",
                   help="do not take a per-output lock directory; use when only one job is running "
                        "over these outputs")
    args = p.parse_args()
    if args.chunk_size <= 0 or args.cutoff_frames < 0:
        p.error("--chunk-size must be greater than zero and --cutoff-frames can't be negative")
    return args


@contextlib.contextmanager
def file_lock(path, enabled=True):
    """mkdir-based lock next to `path`, so several jobs can share a work list.
    As in ../alignatt4llm/run_alignatt4llm.py: the lock stays if there is an error.

    Yields True if this process took the lock, False if someone else holds it.
    """
    if not enabled:
        yield True
        return

    lock = path.with_name(path.name + ".lock")
    try:
        os.mkdir(lock)
    except FileExistsError:
        yield False
        return

    owner = lock / "owner"
    failed = False
    try:
        owner.write_text(f"{socket.gethostname()} pid {os.getpid()}\n")
        yield True
    except Exception as e:  # keep the lock, unlike when the job is interrupted
        failed = True
        with contextlib.suppress(OSError):
            with owner.open("a") as f:
                f.write(f"FAILED {type(e).__name__}: {e}\n")
        raise
    finally:
        if not failed:
            release(lock, owner)


def release(lock, owner):
    with contextlib.suppress(OSError):
        owner.unlink()
    with contextlib.suppress(OSError):
        os.rmdir(lock)


def model_config(args):
    """The configuration of simulstream (examples/doa/README.md there), with two corrections:

    - bow_prefix: the tokenizers of both models mark the beginning of a word by "Ġ", not by a space. With
      the space, no word is ever complete, and nothing is emitted until the end of the audio.
    - audio_subsampling_factor (samples in one audio frame): it is not in the examples, but without it, simulstream 1.0.0 removes 1
      sample instead of 1 frame of the old audio, so the audio buffer only grows up to its maximum."""
    config = {
        **MODELS[args.model],
        "text_history": SimpleNamespace(type=PROCESSORS + "base_streamatt.PunctuationTextHistory"),
        "text_history_max_len": 128,
        "max_new_tokens": 32,
        "speech_chunk_size": args.chunk_size,
        "cutoff_frame_num": args.cutoff_frames,
        "word_level_postprocess": True,
        "bow_prefix": "Ġ",
        "attn_layer": 0,  # not used, because of the average
        "attn_head": None,
        "average_attn_over_layers": True,
    }
    if args.model_path:
        config["hf_model_name"] = args.model_path
    return SimpleNamespace(**config)


def fix_known_bugs(processor):
    """- The tokens are pieces of bytes, e.g. "ĠÄį" is " č". simulstream only joins them, and gives them to
      the model as the text translated so far. Here they are decoded.
    - The token at the end of the generation (END_TOKENS) is taken as a part of the translation. If the
      model generates only this one, because there is nothing to translate, simulstream crashes with "stack
      expects a non-empty TensorList". Here it is an empty translation, and the token is never in the text."""
    decode = processor.processor.tokenizer.convert_tokens_to_string
    generate = processor._do_generate

    def tokens_to_string(tokens):
        tokens = [t for t in tokens or [] if t not in END_TOKENS]
        return decode(tokens) if tokens else ""

    def do_generate(inputs):
        tokens, attentions = generate(inputs)
        if all(t in END_TOKENS for t in tokens):
            return [], attentions
        if len(tokens) == len(attentions) - 1:
            # some end tokens are left out in simulstream, but not their attention, and then the attention
            # is shifted by one token
            tokens = tokens + [END_TOKENS[0]]
        return tokens, attentions

    processor._do_generate = do_generate
    processor.tokens_to_string = tokens_to_string
    processor.build_raw_text_prefix = lambda: tokens_to_string(processor.text_history)


def load_processor(args):
    import torch
    from simulstream.server.speech_processors import build_speech_processor
    if not torch.cuda.is_available():
        sys.exit("no GPU available")
    config = model_config(args)
    log("config: " + json.dumps(vars(config), default=vars, ensure_ascii=False))
    processor = build_speech_processor(config)  # loads the model
    fix_known_bugs(processor)
    return processor


def load_audio(path):
    """16 kHz mono, 16-bit integers."""
    import librosa
    import numpy as np
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, dtype=np.float32)
    return np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)


def simulate(processor, audio, args):
    """Returns [(emission time in seconds, new text)]."""
    from simulstream.server.message_processor import MessageProcessor
    processor.clear()  # the previous file could have failed in the middle
    messages = MessageProcessor(0, processor)
    messages.process_metadata({"sample_rate": SAMPLE_RATE, "source_lang": args.source_lang,
                               "target_lang": args.target_lang})
    chunk = round(args.chunk_size * SAMPLE_RATE)
    updates = []
    for beg in range(0, len(audio), chunk):
        end = min(beg + chunk, len(audio))
        output = messages.process_speech(audio[beg:end].tobytes())
        if output is not None:  # None: the last chunk is shorter, it is processed in end_of_stream
            updates.append((end / SAMPLE_RATE, checked_text(output)))
    updates.append((len(audio) / SAMPLE_RATE, checked_text(messages.end_of_stream())))
    return updates


def checked_text(output):
    if output.deleted_tokens:
        raise ValueError(f"the previous translation was changed, deleted: {output.deleted_string!r}")
    return output.new_string


def output_lines(updates):
    """updates: [(emission time in seconds, new text)] -> lines of the output jsonl.
    The same as in ../alignatt4llm/run_alignatt4llm.py.

    A word can be emitted in pieces, " a ví" + "te u". Then the whole word is in "text" of the update with
    its last piece; until then, its beginning is in "unconfirmed_text"."""
    lines = []
    start = end = 0.0
    pending = ""  # the beginning of an unfinished word
    for i, (time_, text) in enumerate(updates):
        pending += text
        words = pending.split()
        following = next((t for _, t in updates[i + 1:] if t), " ")
        if words and not pending[-1].isspace() and not following[0].isspace():
            pending = words.pop()
        else:
            pending = ""
        if time_ > end:  # updates emitted at the same time have the same start and end
            start, end = end, time_
        lines.append({
            "emission_time": time_,
            "start": start,
            "end": end,
            "text": "".join(" " + w for w in words),
            "unconfirmed_text": " " + pending if pending else "",
            "is_final": i == len(updates) - 1,
        })
    return lines


def write_jsonl(lines, path):
    """Write to a temp file first, so that an interrupted run never leaves a partial .jsonl that the
    skip-if-exists check would later mistake for a finished one."""
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def process_file(processor, inp, out, args):
    log(f"processing {inp} -> {out}")
    audio = load_audio(inp)
    duration = len(audio) / SAMPLE_RATE
    begin = time.time()
    updates = simulate(processor, audio, args)
    seconds = time.time() - begin
    write_jsonl(output_lines(updates), out)
    words = len("".join(text for _, text in updates).split())
    log(f"{out}: {len(updates)} updates, {words} words, {duration:.1f} s of audio, "
        f"RTF {seconds / max(duration, 0.001):.2f}, {gpu_memory()}")


def gpu_memory():
    import torch
    return f"max. GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"


def free_gpu_memory():
    """After an out-of-memory error, so that the next file has a chance."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    missing = [p for p in args.inputs if not p.exists()]
    if missing:
        sys.exit("no such file(s): " + ", ".join(str(p) for p in missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processor = None
    failed = []
    failed_in_row = 0
    for inp in args.inputs:
        out = args.output_dir / f"{inp.stem}.{args.target_lang}.jsonl"
        if out.exists() and not args.overwrite:
            log(f"skip, exists: {out}")
            continue
        try:
            with file_lock(out, enabled=not args.no_lock) as acquired:
                if not acquired:
                    log(f"skip, locked by another job: {out}")
                    continue
                # another worker may have finished it between the check above and the lock being taken
                if out.exists() and not args.overwrite:
                    log(f"skip, exists: {out}")
                    continue

                if processor is None:  # only when there is something to do
                    try:
                        processor = load_processor(args)
                    except Exception:  # not a problem of this file, so release its lock
                        traceback.print_exc()
                        sys.exit("loading the model failed")
                process_file(processor, inp, out, args)
            failed_in_row = 0
        except Exception:
            log(f"ERROR: {inp} failed, its lock stays:")
            traceback.print_exc()
            failed.append(inp)
            failed_in_row += 1
            if failed_in_row == MAX_FAILED_IN_ROW:
                log(f"{failed_in_row} files failed in a row, the model is probably broken, stopping")
                break
        if failed_in_row:
            free_gpu_memory()
    if failed:
        sys.exit(f"{len(failed)} file(s) failed: " + ", ".join(p.name for p in failed))


if __name__ == "__main__":
    main()
