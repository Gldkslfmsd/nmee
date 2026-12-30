#!/usr/bin/env python3
"""Simultaneous speech translation with AlignAtt4LLM (Qwen3-ASR + Gemma 4) over one or more audio files.

Writes one JSONL per input file: <out dir>/<input stem>.<target lang>.jsonl, in the common format
(../offline_canary/README.txt), one line per update:

    {"emission_time": sec, "start": sec, "end": sec, "text": ..., "unconfirmed_text": ..., "is_final": bool}

"text" has whole words only and starts with a space; see output_lines().

The emission time is computation-unaware: it is the audio time received so far.

All settings are the defaults of alignatt-batch. The translation heads are those calibrated for the
language pair in Alignatt4LLM/data/alignatt_heads; if there are none (e.g. fr, pl), the heads shared by
en-de, en-it and en-zh are used. Use --heads for others. Heads in the layers 24-41 are dropped, because
Alignatt4LLM can't use them (KV sharing in Gemma 4 E4B); the next best heads are used instead.

Several jobs can run over the same files: each output is locked (<output>.lock directory) and finished
outputs are skipped. If a file fails, the error is printed, its lock stays, so that other jobs don't try
it again, and the job goes on with the next file. After a failure or a killed job, remove the *.lock
directory before running again.

Known bugs of Alignatt4LLM are worked around here, see fix_known_bugs(). One of them loses text: when the
current sentence is too long for the LLM, it is printed, dropped, and the simulation goes on.

Example:
    Alignatt4LLM/.venv-inference/bin/python run_alignatt4llm.py -t cs -o cs \\
        ../../earnings-25/testset-segmented/audio/*.mp3
"""
import argparse
import contextlib
import json
import os
import socket
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent

HEADS_DIR = HERE / "Alignatt4LLM" / "data" / "alignatt_heads"
SHARED_HEADS = HEADS_DIR / "translation_heads_shared_kernel_top8.json"

# Gemma 4 E4B: 42 layers, the last 18 (num_kv_shared_layers) have no keys of their own, and Alignatt4LLM
# refuses heads from them.
FIRST_KV_SHARED_LAYER = 42 - 18

# Shorter audio is not sent to the ASR, there can't be a word in it.
MIN_ASR_SECONDS = 0.1

# After an engine of vLLM dies, all the next files fail.
MAX_FAILED_IN_ROW = 3

# Alignatt4LLM knows only cs, de, en, it, zh. These are the names for the prompt of the LLM.
MORE_LANGUAGES = {
    "es": "Spanish", "fr": "French", "hu": "Hungarian", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "uk": "Ukrainian",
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
    p.add_argument("-t", "--target-lang", required=True,
                   help="target language code; one per run, because the models are loaded for it")
    p.add_argument("--chunk-ms", type=int, default=850,
                   help="audio received per update, in ms (default: 850)")
    p.add_argument("--heads", type=Path, help="json with translation heads (default: see above)")
    p.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    p.add_argument("--no-lock", action="store_true",
                   help="do not take a per-output lock directory; use when only one job is running "
                        "over these outputs")
    args = p.parse_args()
    if args.chunk_ms <= 0:
        p.error("--chunk-ms must be greater than zero")
    return args


@contextlib.contextmanager
def file_lock(path, enabled=True):
    """mkdir-based lock next to `path`, so several jobs can share a work list.
    As in ../offline_canary/run_canary.py, but the lock stays if there is an error.

    Yields True if this process took the lock, False if someone else holds it.
    mkdir is atomic on POSIX filesystems, which is what makes this safe without
    any coordination between the workers.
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


def register_languages(*codes):
    """An unknown target language would be silently replaced by German in Alignatt4LLM."""
    from alignatt4llm.runtime import LANGUAGE_CODE_TO_NAME, LANGUAGE_NAME_TO_CODE
    for code in codes:
        if code not in LANGUAGE_CODE_TO_NAME:
            if code not in MORE_LANGUAGES:
                sys.exit(f"unknown language {code!r}: add its name to MORE_LANGUAGES")
            LANGUAGE_CODE_TO_NAME[code] = MORE_LANGUAGES[code]
            LANGUAGE_NAME_TO_CODE[MORE_LANGUAGES[code]] = code


def choose_heads(args):
    if args.heads:
        heads = args.heads.resolve()
    else:
        heads = HEADS_DIR / (f"translation_heads_google_gemma-4-E4B-it_"
                             f"{args.source_lang}-{args.target_lang}.json")
        if not heads.is_file():
            log(f"warning: no heads calibrated for {args.source_lang}-{args.target_lang}, "
                f"using the shared ones")
            heads = SHARED_HEADS
    if not heads.is_file():
        sys.exit(f"no such file: {heads}")
    log(f"translation heads: {heads}")
    return heads


def write_usable_heads(heads, path):
    """Copy the json with heads without those in the KV-shared layers. The order is kept, best first."""
    data = json.loads(heads.read_text(encoding="utf-8"))
    ranked = data["token_alignment_heads"]
    usable = [h for h in ranked if h["layer"] < FIRST_KV_SHARED_LAYER]
    if not usable:
        sys.exit(f"no usable heads in {heads}")
    path.write_text(json.dumps({**data, "token_alignment_heads": usable}), encoding="utf-8")
    log(f"dropped {len(ranked) - len(usable)} of {len(ranked)} heads, they are in KV-shared layers")
    return usable


def alignatt_defaults():
    """The default options of alignatt-batch."""
    from alignatt4llm.cli import batch
    argv = sys.argv
    sys.argv = ["alignatt-batch", "--inputs", "-", "--output-dir", "-"]
    try:
        return batch.parse_args()
    finally:
        sys.argv = argv


def load_processor(args):
    from alignatt4llm.simulstream_processor import CascadeAlignAttProcessor
    register_languages(args.source_lang, args.target_lang)
    fix_known_bugs()
    config = alignatt_defaults()
    config.source_lang_code = args.source_lang
    config.target_lang_code = args.target_lang
    config.chunk_ms = args.chunk_ms
    config.speech_chunk_size = args.chunk_ms / 1000
    with tempfile.TemporaryDirectory() as tmp:
        heads = Path(tmp) / "heads.json"
        usable = write_usable_heads(choose_heads(args), heads)
        used = usable[:config.translation_alignatt_top_k_heads]
        log("using heads (layer, head): " + ", ".join(f"({h['layer']}, {h['head']})" for h in used))
        config.translation_alignatt_heads_path = str(heads)
        return CascadeAlignAttProcessor(config)  # loads the models and the heads


def prompt_is_too_long(error):
    return isinstance(error, RuntimeError) and any(
        m in str(error) for m in ("exceeds the observer's max_prompt_tokens",
                                  "MT prompt exhausted the context window"))


def drop_long_sentence(session):
    """Keep what is translated so far, because the output can only grow, and forget the rest."""
    state = session.state
    accepted = state.partial_translation.accepted_target
    if len(state.utt_translations) < len(state.utt_sources):
        # A finished sentence is too long. The text after it is not affected.
        log(f"  the dropped sentence: {state.utt_sources[len(state.utt_translations)]!r}")
        last = len(state.utt_translations) == len(state.utt_sources) - 1
        state.utt_translations.append(accepted if last else "")
        if not last:
            return
    else:
        # The current unfinished sentence is too long. Start again after the audio received so far.
        log(f"  the dropped sentence: {session.current_live_asr_tail_text()!r}")
        state.utt_sources.append(session.current_live_asr_tail_text())
        state.utt_translations.append(accepted)
        state.utt_timestamps.append(len(state.source))
        state.asr_hypotheses = [""]
        state.partial_word_timestamps_ms = []
    log(f"  its translation so far: {accepted!r}")
    session.translation_units.reset_partial_state()


def fix_known_bugs():
    """Work around the crashes of Alignatt4LLM, without changing its code."""
    from alignatt4llm import runtime
    find_end_time = runtime.find_end_time
    transcribe_audio = runtime.CascadeSession.transcribe_audio
    render_translation = runtime.CascadeSession.render_translation

    def safe_find_end_time(word_alignments, position, text):
        """IndexError if there is no word before the punctuation, e.g. "... hello". None means that
        nothing is committed in this update, as when the words don't match the text."""
        try:
            return find_end_time(word_alignments, position, text)
        except IndexError:
            log(f"warning: no word before the punctuation at {position}, not committed: {text!r}")
            return None

    def safe_transcribe_audio(self, *, is_final_chunk=False):
        """The ASR fails with empty or very short audio (up to 200 samples): at the end, when the last
        sentence ends with the audio."""
        left = (len(self.state.source) - self.state.utt_timestamps[-1]) / runtime.SAMPLE_RATE
        if left < MIN_ASR_SECONDS:
            log(f"warning: no audio left for the ASR ({left:.3f} s), skipped")
            return None
        return transcribe_audio(self, is_final_chunk=is_final_chunk)

    def safe_render_translation(self):
        while True:  # each drop removes one sentence, so it ends
            try:
                return render_translation(self)
            except RuntimeError as e:
                if not prompt_is_too_long(e):
                    raise
                log(f"ERROR: at {self.current_audio_seconds():.2f} s: {e}")
                log(traceback.format_exc().rstrip())
                drop_long_sentence(self)
                log("the sentence is too long for the LLM, buffers reset, continuing")

    runtime.find_end_time = safe_find_end_time
    runtime.CascadeSession.transcribe_audio = safe_transcribe_audio
    runtime.CascadeSession.render_translation = safe_render_translation


def new_texts(updates):
    """The updates have the whole translation so far, which only grows, maybe in the middle of a word.
    Returns [(emission time, new text)]."""
    new = []
    previous = ""
    for u in updates:
        text = u["translation_text"]
        if not text.startswith(previous):
            raise ValueError(f"update {u['update_idx']} changes the previous translation")
        new.append((u["audio_processed_ms"] / 1000, text[len(previous):]))
        previous = text
    return new


def output_lines(updates):
    """updates: [(emission time in seconds, new text)] -> lines of the output jsonl.

    A word can be emitted in pieces, " a ví" + "te u". Then the whole word is in "text" of the update with
    its last piece; until then, its beginning is in "unconfirmed_text"."""
    lines = []
    start = end = 0.0
    pending = ""  # the beginning of an unfinished word
    for i, (time, text) in enumerate(updates):
        pending += text
        words = pending.split()
        following = next((t for _, t in updates[i + 1:] if t), " ")
        if words and not pending[-1].isspace() and not following[0].isspace():
            pending = words.pop()
        else:
            pending = ""
        if time > end:  # updates emitted at the same time have the same start and end
            start, end = end, time
        lines.append({
            "emission_time": time,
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
    from alignatt4llm.cli.batch import run_single_audio
    log(f"processing {inp} -> {out}")
    result = run_single_audio(processor, str(inp), args.chunk_ms, args.target_lang)
    duration = result["audio_duration_ms"] / 1000
    updates = new_texts(result["stream_updates"])
    write_jsonl(output_lines(updates), out)
    log(f"{out}: {len(updates)} updates, {duration:.1f} s of audio, RTF {result['rtf']:.2f}")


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
                        sys.exit("loading the models failed")
                process_file(processor, inp, out, args)
            failed_in_row = 0
        except Exception:
            log(f"ERROR: {inp} failed, its lock stays:")
            traceback.print_exc()
            failed.append(inp)
            failed_in_row += 1
            if failed_in_row == MAX_FAILED_IN_ROW:
                log(f"{failed_in_row} files failed in a row, the models are probably broken, stopping")
                break
    if failed:
        sys.exit(f"{len(failed)} file(s) failed: " + ", ".join(p.name for p in failed))


if __name__ == "__main__":
    main()
