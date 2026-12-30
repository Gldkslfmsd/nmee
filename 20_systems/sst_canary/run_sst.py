#!/usr/bin/env python3
"""Simultaneous speech translation with Canary (SimulStreaming, AlignAtt) over one or more audio files.

Writes one JSONL per (input file, target lang): <out dir>/<input stem>.<target lang>.jsonl, in the
common format (../offline_canary/README.txt), one line per update:

    {"emission_time": sec, "start": sec, "end": sec, "text": ..., "unconfirmed_text": ..., "is_final": bool}

"text" has whole words only and starts with a space; see output_lines().

The simulation is computation-unaware: the emission time is the audio time received so far.

Several jobs can run over the same files: each output is locked (<output>.lock directory) and finished
outputs are skipped. If a job is killed, remove its *.lock directory before running again.

Known bug: when the model repeats itself, the forced prefix can fill the whole decoder, and NeMo fails:
with an IndexError in format_hypotheses (greedy), or with a CUDA error that breaks the whole process (beam
search). So the length is checked before each update. When the decoder is full, the state is printed, the
buffers are reset, and the simulation goes on with the same file. To be fixed in SimulStreaming.

When SimulStreaming crashes on a file with any other IndexError, the error is printed in full, and
<output>.part (the translation until the error) and <output>.lock stay there, so that no job takes the
file again. The other files are processed, and the exit code is 1. To retry the file, remove its .lock.

Example:
    python3 run_sst.py -t pl -o pl ../../earnings-25/testset-segmented/audio/*.mp3
"""
import argparse
import contextlib
import json
import logging
import os
import re
import socket
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000

# Special tokens such as <|endoftext|>, with the preceding spaces: "a <|endoftext|> b" -> "a b"
SPECIAL = re.compile(r"\s*<\|[^|<>]*\|>")
# without a space before the next word, a space is added: "a<|endoftext|>b" -> "a b"
SPECIAL_BEFORE_WORD = re.compile(r"(?:\s*<\|[^|<>]*\|>)+(?=\w)")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="input audio file(s)")
    p.add_argument("-o", "--output-dir", type=Path, default=Path("."),
                   help="directory for the .jsonl outputs (default: cwd)")
    p.add_argument("-s", "--source-lang", default="en", help="source language code (default: en)")
    p.add_argument("-t", "--target-lang", nargs="+", required=True,
                   help="target language code(s); one output file per code. Same as the source: ASR")
    p.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    p.add_argument("--no-lock", action="store_true",
                   help="do not take a per-output lock directory; use when only one job is running "
                        "over these outputs")
    p.add_argument("--simulstreaming-dir", type=Path, default=HERE / "SimulStreaming",
                   help="checkout of SimulStreaming, branch canary-alignatt (default: %(default)s)")

    g = p.add_argument_group("Canary and AlignAtt")
    g.add_argument("-m", "--model-path", default=None,
                   help="local .nemo model (default: download nvidia/canary-1b-v2)")
    g.add_argument("--min-chunk-size", type=float, default=1.5,
                   help="audio received per update, in seconds (default: 1.5, as in the cs and fr outputs)")
    g.add_argument("--audio-max-len", type=float, default=30.0,
                   help="audio buffer, in seconds (default: 30)")
    g.add_argument("--frame-threshold", type=int, default=4, help="AlignAtt threshold (default: 4)")
    g.add_argument("--max-context-len", type=int, default=256, help="in tokens (default: 256)")
    g.add_argument("--beams", type=int, default=1)
    g.add_argument("--decoder", choices=["beam", "greedy"], default=None,
                   help="default: greedy for 1 beam, otherwise beam")
    g.add_argument("--strip-incomplete-words", action="store_true")
    g.add_argument("--decoder-context", action="store_true")
    p.add_argument("-l", "--log-level", default="WARNING",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = p.parse_args()
    if args.min_chunk_size <= 0:
        p.error("--min-chunk-size must be greater than zero")
    return args


class FileCrashed(Exception):
    """SimulStreaming crashed on this file. `updates` are those before the crash, as from simulate()."""
    def __init__(self, updates):
        super().__init__()
        self.updates = updates


@contextlib.contextmanager
def file_lock(path, enabled=True):
    """mkdir-based lock next to `path`, so several jobs can share a work list.
    The same as in ../offline_canary/run_canary.py, but the lock stays there after FileCrashed.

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

    keep = False
    try:
        (lock / "owner").write_text(f"{socket.gethostname()} pid {os.getpid()}\n")
        yield True
    except FileCrashed:
        keep = True
        raise
    finally:
        if not keep:
            remove_lock(lock)


def remove_lock(lock):
    try:
        (lock / "owner").unlink()
    except OSError:
        pass
    try:
        os.rmdir(lock)
    except OSError:
        pass


def load_model(args):
    """The SimulCanaryASR object; the model is loaded once for all files and languages."""
    if not (args.simulstreaming_dir / "simulstreaming_canary.py").is_file():
        sys.exit(f"no simulstreaming_canary.py in {args.simulstreaming_dir}. Get it by:\n"
                 f"  git clone -b canary-alignatt https://github.com/ufal/SimulStreaming "
                 f"{args.simulstreaming_dir}\nor use --simulstreaming-dir")
    sys.path.insert(0, str(args.simulstreaming_dir.resolve()))
    from simulstreaming_canary import simul_asr_factory
    asr, _ = simul_asr_factory(argparse.Namespace(
        model_path=args.model_path, decoder=args.decoder, beams=args.beams,
        frame_threshold=args.frame_threshold, audio_max_len=args.audio_max_len,
        max_context_len=args.max_context_len, source_lang=args.source_lang,
        target_lang=args.target_lang[0], task="translate",
        strip_incomplete_words=args.strip_incomplete_words, decoder_context=args.decoder_context,
        log_level=args.log_level))
    return asr


def set_languages(asr, source, target):
    asr.default_prompt.update(source_lang=source, target_lang=target,
                              task="transcribe" if source == target else "translate")


def load_audio(path):
    import librosa
    import numpy as np
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, dtype=np.float32)
    return audio


def log_error(online, name, time):
    """Print the exception being handled, with the full traceback and the state of SimulStreaming.
    Call it before online.init(), which clears the state."""
    log(f"ERROR: {name}: exception at {time:.2f} s of the audio")
    log(traceback.format_exc().rstrip())
    try:
        start = online.audio_buffer_offset
        chunks = [len(a) / SAMPLE_RATE for a in online.audio_history]
        prefix = [t for out in online.output_history for t in out]
        log(f"  audio buffer: {start:.2f}-{start + sum(chunks):.2f} s, chunks: "
            + " ".join(f"{c:.2f}" for c in chunks))
        log(f"  not yet in the buffer: {len(online.audio_chunks)} chunks; is_last: {online.is_last}")
        log(f"  tokens per chunk in the forced prefix: {[len(out) for out in online.output_history]}")
        log(f"  forced prefix, token ids: {prefix}")
        log(f"  forced prefix, text: {online.model.tokenizer.ids_to_text(prefix)!r}")
    except Exception as e:  # printing must not stop the run
        log(f"  the state can't be printed: {e!r}")


class DecoderFull(IndexError):
    """The prompt with the forced prefix leaves no free position in the decoder."""


def check_decoder(online):
    """Raise DecoderFull if the next update would not fit in the decoder. NeMo doesn't check it."""
    context, prefix = ([t for out in buffer for t in out]
                       for buffer in (online.context_buffer, online.output_history))
    length = online.asr.construct_prompt(context=context, prefix=prefix)[1].shape[1]
    limit = online.model.transf_decoder.max_sequence_length
    if length >= limit:
        raise DecoderFull(f"prompt and forced prefix have {length} tokens, the decoder has {limit} positions")


def is_full_decoder(error):
    """Is it the known bug (see above)? If it was not found by check_decoder, it is recognized by the
    function that raised the IndexError."""
    return isinstance(error, DecoderFull) or traceback.extract_tb(error.__traceback__)[-1].name == "format_hypotheses"


def remove_special(text):
    return SPECIAL.sub("", SPECIAL_BEFORE_WORD.sub(" ", text))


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


def simulate(online, audio, chunk_size, name):
    """Feed the audio by chunks. Returns the updates for output_lines(): [(emission time, new text)].
    `name` of the audio is for the log.

    After the known bug, the buffers are reset and the current chunk is processed again with the next one.
    Any other IndexError is printed in full and raised as FileCrashed."""
    duration = len(audio) / SAMPLE_RATE
    updates = []
    failed = resets = 0

    def emit(output, time):
        if output and output.get("text"):
            updates.append((time, remove_special(output["text"])))

    online.init(offset=0.0)
    step, begin = 0, 0.0
    while begin < duration:
        step += 1
        end = min(duration, step * chunk_size)
        chunk = audio[round(begin * SAMPLE_RATE):round(end * SAMPLE_RATE)]
        online.insert_audio_chunk(chunk)
        try:
            check_decoder(online)
            emit(online.process_iter(), end)
        except AssertionError:  # no output for this chunk; its audio stays in the buffer
            failed += 1
        except IndexError as e:
            log_error(online, name, end)
            if not is_full_decoder(e):
                raise FileCrashed(updates)
            resets += 1
            log(f"warning: {name}: decoder is full at {end:.1f} s, buffers reset, continuing")
            online.init(offset=begin)
            online.insert_audio_chunk(chunk)
        begin = end
    try:
        check_decoder(online)
        emit(online.finish(), duration)
    except IndexError as e:
        log_error(online, name, duration)
        if not is_full_decoder(e):
            raise FileCrashed(updates)
        resets += 1
        log(f"warning: {name}: decoder is full at the end, {duration:.1f} s")
    if resets:
        log(f"warning: {name}: decoder was full {resets} times")
    if failed:
        log(f"warning: {name}: {failed} of {step} updates failed with AssertionError")
    return updates


def write_jsonl(lines, path, finished=True):
    """Write to a temp file first, so that an interrupted run never leaves a partial .jsonl that the
    skip-if-exists check would later mistake for a finished one. If not `finished`, only the temp file is left."""
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if finished:
        os.replace(tmp, path)


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s\t%(message)s")
    missing = [p for p in args.inputs if not p.exists()]
    if missing:
        sys.exit("no such file(s): " + ", ".join(str(p) for p in missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    asr = online = None
    crashed = []
    for inp in args.inputs:
        for tgt in args.target_lang:
            out = args.output_dir / f"{inp.stem}.{tgt}.jsonl"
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

                    if asr is None:  # only when there is something to do
                        asr = load_model(args)
                        from simulstreaming_canary import SimulCanaryOnline
                        online = SimulCanaryOnline(asr)
                    log(f"processing {inp} -> {out}")
                    set_languages(asr, args.source_lang, tgt)
                    audio = load_audio(inp)
                    updates = simulate(online, audio, args.min_chunk_size, inp.name)
                    write_jsonl(output_lines(updates), out)
            except FileCrashed as e:
                crashed.append(out)
                lines = [{**line, "is_final": False} for line in output_lines(e.updates)]
                write_jsonl(lines, out, finished=False)
                log(f"CRASHED: {out}: .part and .lock are left there")
                continue
            log(f"{out}: {len(updates)} updates, {len(audio) / SAMPLE_RATE:.1f} s of audio")

    if crashed:
        sys.exit(f"crashed on {len(crashed)} file(s): " + ", ".join(str(p) for p in crashed))


if __name__ == "__main__":
    main()
