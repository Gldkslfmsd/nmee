"""Translate audio files sequentially with the systems/simulstream package."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

WORKSPACE_ROOT = Path(__file__).resolve().parent
SIMULSTREAM_ROOT = WORKSPACE_ROOT / "systems" / "simulstream"
DEFAULT_ARCHIVE_URL = "https://zenodo.org/records/18762168/files/earnings25.zip?download=1"
DEFAULT_EXTRACT_DIR = WORKSPACE_ROOT / "data"
DEFAULT_ARCHIVE = DEFAULT_EXTRACT_DIR / "earnings25.zip"
DEFAULT_AUDIO_DIR = DEFAULT_EXTRACT_DIR / "earnings-25" / "testset-segmented" / "audio"
DEFAULT_PROCESSOR_CONFIGS = {
    "canary": SIMULSTREAM_ROOT / "config" / "canary_streamatt.yaml",
    "phi4-multimodal": SIMULSTREAM_ROOT / "config" / "phi4multimodal_doa.yaml",
    "qwen3-omni": SIMULSTREAM_ROOT / "config" / "qwen3_omni_doa.yaml",
}
PROCESSOR_TYPES = {
    "canary": "simulstream.server.speech_processors.canary_streamatt.CanaryStreamAtt",
    "phi4-multimodal": "simulstream.server.speech_processors.phi4multimodal_doa.Phi4MultimodalDOA",
    "qwen3-omni": "simulstream.server.speech_processors.qwenomni_doa.Qwen3OmniDOA",
}
SAMPLE_RATE = 16_000

DEFAULT_MODEL_CONFIGS = {
    "phi4-multimodal": {
        "type": PROCESSOR_TYPES["phi4-multimodal"],
        "hf_model_name": "microsoft/Phi-4-multimodal-instruct",
        "prompt": "Translate the audio to {tgt_lang}:",
        "text_history": {
            "type": "simulstream.server.speech_processors.base_streamatt.FixedWordsTextHistory",
            "history_words": 10,
        },
        "speech_chunk_size": 1.5,
        "detokenizer_type": "canary",
        "attn_layer": 0,
        "average_attn_over_layers": True,
        "audio_subsampling_factor": 1280,
        "audio_history_max_duration": 40,
        "max_new_tokens": 32,
        "cutoff_frame_num": 16,
        "text_history_max_len": 256,
        "word_level_postprocess": False,
    },
    "qwen3-omni": {
        "type": PROCESSOR_TYPES["qwen3-omni"],
        "hf_model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "prompt": "Translate the audio from {src_lang} to {tgt_lang}.",
        "text_history": {
            "type": "simulstream.server.speech_processors.base_streamatt.FixedWordsTextHistory",
            "history_words": 10,
        },
        "speech_chunk_size": 1.5,
        "detokenizer_type": "canary",
        "attn_layer": 0,
        "average_attn_over_layers": True,
        "audio_subsampling_factor": 640,
        "audio_history_max_duration": 40,
        "max_new_tokens": 32,
        "cutoff_frame_num": 16,
        "text_history_max_len": 256,
        "word_level_postprocess": False,
    },
}

if TYPE_CHECKING:
    import numpy as np


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _to_namespace(item) for key, item in value.items()})
    return value


def load_processor_config(model, processor_config: Path, custom_config: bool, config_loader):
    if processor_config.is_file():
        return config_loader(str(processor_config))

    if not custom_config and model in DEFAULT_MODEL_CONFIGS:
        print(
            f"Processor config '{processor_config}' is missing; using built-in "
            f"defaults for {model}.",
            flush=True,
        )
        return _to_namespace(DEFAULT_MODEL_CONFIGS[model])

    return config_loader(str(processor_config))


@dataclass
class SegmentRecord:
    start_ms: int
    end_ms: int
    emission_ms: float
    text: str


if str(SIMULSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULSTREAM_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a SimulStreaming speech model sequentially on Earnings25 audio."
    )
    parser.add_argument("--download", action="store_true", help="Download and extract the dataset if needed.")
    parser.add_argument("--download-url", default=DEFAULT_ARCHIVE_URL)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to output_{target language}, with a model suffix for non-Canary models.",
    )
    parser.add_argument(
        "--model",
        choices=list(DEFAULT_PROCESSOR_CONFIGS),
        default="canary",
        help="Model family to use (default: canary).",
    )
    parser.add_argument(
        "--processor-config",
        type=Path,
        default=None,
        help="Optional processor YAML. Defaults to the config for --model.",
    )
    parser.add_argument(
        "--start-hours",
        type=float,
        default=0.0,
        help="Start of the cumulative audio window.",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Length of the cumulative audio window.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--source-lang", default="en")
    parser.add_argument("--target-lang", default="fr", help="Use cs for Czech.")
    parser.add_argument(
        "--task",
        choices=["asr", "ast", "transcribe", "translate", "s2t_translation"],
        default="translate",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional local model path (.nemo for Canary; Hugging Face model path for Phi-4/Qwen3).",
    )
    parser.add_argument("--min-chunk-size", type=float, default=1.5)
    parser.add_argument("--audio-max-len", type=float, default=40.0)
    parser.add_argument("--frame-threshold", type=int, default=16)
    parser.add_argument("--max-context-len", type=int, default=256)
    parser.add_argument("--beams", type=int, default=3, help="Canary beam count.")
    parser.add_argument(
        "--decoder",
        choices=["beam", "greedy"],
        default="beam",
        help="Canary decoder strategy.",
    )
    parser.add_argument("--strip-incomplete-words", action="store_true")
    parser.add_argument(
        "--decoder-context",
        action="store_true",
        default=False,
        help="Enable Canary decoder context.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--debug-model-output",
        action="store_true",
        help="Log raw tokens, decoded text, and prompt history for the first 12 chunks.",
    )
    parser.add_argument(
        "-l",
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
    )
    return parser


def download_and_extract(url: str, archive: Path, extract_dir: Path) -> None:
    expected_audio = extract_dir / "earnings-25" / "testset-segmented" / "audio"
    if expected_audio.is_dir() and any(
        path.is_file() and path.suffix.lower() in {".mp3", ".wav"}
        for path in expected_audio.iterdir()
    ):
        print(f"Using existing extraction: {extract_dir}", flush=True)
        return

    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading dataset to {archive} ...", flush=True)
        urllib.request.urlretrieve(url, archive)
    else:
        print(f"Using existing archive: {archive}", flush=True)

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive} to {extract_dir} ...", flush=True)
    with zipfile.ZipFile(archive) as archive_file:
        archive_file.extractall(extract_dir)


def collect_audio_files(audio_dir: Path, recursive: bool) -> list[Path]:
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory does not exist: {audio_dir}")

    candidates = audio_dir.rglob("*") if recursive else audio_dir.iterdir()
    files = sorted(
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in {".mp3", ".wav"}
    )
    if not files:
        raise FileNotFoundError(
            f"No WAV or MP3 files found under {audio_dir}. "
            "Check that the dataset is present and the audio directory is correct."
        )
    return files


def get_audio_duration(path: Path) -> float:
    import librosa

    return float(librosa.get_duration(path=str(path)))


def select_jobs(
    audio_files: list[Path],
    output_dir: Path,
    start_hours: float,
    hours: float | None,
    overwrite: bool,
) -> list[tuple[Path, Path]]:
    if start_hours < 0:
        raise ValueError("--start-hours must be non-negative")
    if hours is not None and hours <= 0:
        raise ValueError("--hours must be greater than zero")

    window_start = start_hours * 3600.0
    window_end = None if hours is None else window_start + hours * 3600.0
    cumulative = 0.0
    jobs: list[tuple[Path, Path]] = []
    selected_duration = 0.0

    for audio_path in audio_files:
        duration = get_audio_duration(audio_path)
        segment_start = cumulative
        cumulative += duration

        if segment_start < window_start:
            continue
        if window_end is not None and segment_start >= window_end:
            break

        output_path = output_dir / f"{audio_path.stem}.json"
        if overwrite or not output_path.exists():
            jobs.append((audio_path, output_path))
            selected_duration += duration

    print(
        f"Selected {len(jobs)} files ({selected_duration / 3600.0:.2f} hours), "
        f"window {start_hours:.2f}h to {('end' if hours is None else f'{start_hours + hours:.2f}h')}.",
        flush=True,
    )
    return jobs


def load_audio(path: Path) -> np.ndarray:
    import librosa
    import numpy as np

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, dtype=np.float32)
    return audio


def to_int16(audio: np.ndarray) -> np.ndarray:
    import numpy as np

    return np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)


def ensure_cuda_architecture_supported(torch) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for translation, but PyTorch cannot access a CUDA device. "
            "Install a CUDA-enabled PyTorch build and check your NVIDIA driver."
        )

    torch.cuda.set_device(0)
    device_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    supported_architectures = torch.cuda.get_arch_list()
    same_major_supported = [
        int(architecture.removeprefix("sm_"))
        for architecture in supported_architectures
        if architecture.startswith("sm_")
        and architecture[3:].isdigit()
        and int(architecture[3:]) // 10 == major
        and int(architecture[3:]) % 10 <= minor
    ]
    if not same_major_supported:
        raise RuntimeError(
            f"GPU {device_name} has CUDA capability sm_{major}{minor}, which is not supported "
            f"by this PyTorch build ({', '.join(supported_architectures)}). Request a "
            "MetaCentrum GPU compatible with this build or install PyTorch with sm_61 support."
        )
    print(f"Using CUDA device 0: {device_name} (sm_{major}{minor})", flush=True)


def check_optional_model_dependencies(model: str) -> None:
    if model == "phi4-multimodal":
        try:
            from transformers import AutoModelForCausalLM  # noqa: F401
            import accelerate  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Phi-4-Multimodal requires Transformers and Accelerate. "
                "Install them with `python -m pip install -e "
                "\"systems/simulstream[phi4]\"` from the workspace root."
            ) from error
        return

    if model != "qwen3-omni":
        return

    try:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Qwen3-Omni requires Transformers 5.2.0 or later. Install it with "
            "`python -m pip install -e \"systems/simulstream[qwen3-omni]\"` "
            "from the workspace root."
        ) from error

    try:
        import qwen_omni_utils  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Qwen3-Omni requires qwen-omni-utils. Install it with "
            "`python -m pip install -e \"systems/simulstream[qwen3-omni]\"` "
            "from the workspace root."
        ) from error


def audio_history_duration_for_model(model: str, duration: float) -> int | float:
    if model == "canary":
        return duration
    if not duration.is_integer():
        raise ValueError(
            "--audio-max-len must be a whole number of seconds for decoder-only attention models."
        )
    return int(duration)


def detokenize_output_tokens(speech_processor, tokens: list[str], model: str) -> str:
    if model in ("phi4-multimodal", "qwen3-omni"):
        return speech_processor.processor.tokenizer.convert_tokens_to_string(tokens)
    return speech_processor.tokens_to_string(tokens)


def install_decoded_text_history(speech_processor, model: str) -> None:
    if model not in ("phi4-multimodal", "qwen3-omni"):
        return

    tokenizer = speech_processor.processor.tokenizer

    def build_text_history_prefix() -> str:
        return tokenizer.convert_tokens_to_string(speech_processor.text_history or [])

    speech_processor.build_raw_text_prefix = build_text_history_prefix


def process_audio_file(speech_processor, audio_path: Path, args: argparse.Namespace) -> dict:
    from simulstream.server.message_processor import MessageProcessor

    target_lang = args.target_lang
    if args.task in {"asr", "transcribe"}:
        target_lang = args.source_lang

    audio = load_audio(audio_path)
    message_processor = MessageProcessor(0, speech_processor)
    message_processor.process_metadata(
        {
            "sample_rate": SAMPLE_RATE,
            "source_lang": args.source_lang,
            "target_lang": target_lang,
        }
    )

    segments: list[SegmentRecord] = []
    output_tokens: list[str] = []
    chunk_samples = max(1, round(speech_processor.speech_chunk_size * SAMPLE_RATE))
    audio_int16 = to_int16(audio)

    for chunk_index, chunk_start in enumerate(
        range(0, len(audio_int16), chunk_samples), start=1
    ):
        chunk_end = min(chunk_start + chunk_samples, len(audio_int16))
        chunk = audio_int16[chunk_start:chunk_end]
        history_before = ""
        if (
            args.debug_model_output
            and args.model in ("phi4-multimodal", "qwen3-omni")
            and chunk_index <= 12
        ):
            history_before = speech_processor.build_raw_text_prefix()
        output = message_processor.process_speech(chunk.tobytes())
        if output and output.new_tokens:
            output_tokens.extend(output.new_tokens)
            decoded_chunk = detokenize_output_tokens(
                speech_processor, output.new_tokens, args.model
            )
            if args.debug_model_output and chunk_index <= 12:
                print(
                    json.dumps(
                        {
                            "debug_chunk": chunk_index,
                            "history_before": history_before[-500:],
                            "raw_tokens": output.new_tokens,
                            "package_text": output.new_string,
                            "decoded_text": decoded_chunk,
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )
            segments.append(
                SegmentRecord(
                    start_ms=0,
                    end_ms=0,
                    emission_ms=chunk_end * 1000.0 / SAMPLE_RATE,
                    text=decoded_chunk,
                )
            )

    final_output = message_processor.end_of_stream()
    if final_output.new_tokens:
        output_tokens.extend(final_output.new_tokens)
        segments.append(
            SegmentRecord(
                start_ms=0,
                end_ms=0,
                emission_ms=0.0,
                text=detokenize_output_tokens(
                    speech_processor, final_output.new_tokens, args.model
                ),
            )
        )

    if args.model in ("phi4-multimodal", "qwen3-omni"):
        final_text = detokenize_output_tokens(speech_processor, output_tokens, args.model)
    else:
        final_text = " ".join(segment.text for segment in segments).strip()
    if args.debug_model_output:
        print(
            json.dumps(
                {"debug_final_text": final_text},
                ensure_ascii=True,
            ),
            flush=True,
        )

    return {
        "audio_path": str(audio_path),
        "model": args.model,
        "source_lang": args.source_lang,
        "target_lang": target_lang,
        "task": args.task,
        "duration_seconds": len(audio_int16) / SAMPLE_RATE,
        "final_text": final_text,
        "segments": [asdict(segment) for segment in segments],
    }


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s\t%(message)s",
    )

    if args.output_dir is None:
        model_suffix = "" if args.model == "canary" else f"_{args.model}"
        args.output_dir = WORKSPACE_ROOT / f"output_{args.target_lang}{model_suffix}"

    if args.download:
        download_and_extract(args.download_url, args.archive, args.extract_dir)

    try:
        audio_files = collect_audio_files(args.audio_dir, args.recursive)
    except FileNotFoundError:
        download_and_extract(args.download_url, args.archive, args.extract_dir)
        audio_files = collect_audio_files(args.audio_dir, args.recursive)

    import torch

    ensure_cuda_architecture_supported(torch)

    jobs = select_jobs(
        audio_files,
        args.output_dir,
        args.start_hours,
        args.hours,
        args.overwrite,
    )
    if not jobs:
        print("Nothing to process.")
        return

    from simulstream.config import yaml_config
    from simulstream.server.speech_processors import build_speech_processor

    processor_config = args.processor_config or DEFAULT_PROCESSOR_CONFIGS[args.model]
    config = load_processor_config(
        args.model,
        processor_config,
        args.processor_config is not None,
        yaml_config,
    )
    expected_processor_type = PROCESSOR_TYPES[args.model]
    if config.type != expected_processor_type:
        raise ValueError(
            f"Model '{args.model}' requires processor type '{expected_processor_type}', "
            f"but config '{processor_config}' specifies '{config.type}'."
        )
    config.speech_chunk_size = args.min_chunk_size
    config.audio_history_max_duration = audio_history_duration_for_model(
        args.model, args.audio_max_len
    )
    config.cutoff_frame_num = args.frame_threshold
    config.text_history_max_len = args.max_context_len
    config.num_beams = args.beams
    config.decoder = args.decoder
    config.model_path = args.model_path
    config.word_level_postprocess = args.strip_incomplete_words
    config.decoder_context = args.decoder_context
    if args.model_path:
        if args.model == "canary":
            config.model_path = args.model_path
        else:
            config.hf_model_name = args.model_path
    check_optional_model_dependencies(args.model)
    speech_processor = build_speech_processor(config)
    install_decoded_text_history(speech_processor, args.model)
    if args.debug_model_output and args.model in ("phi4-multimodal", "qwen3-omni"):
        print(
            json.dumps(
                {
                    "debug_model": args.model,
                    "tokenizer_class": type(speech_processor.processor.tokenizer).__name__,
                    "tokenizer_name": config.hf_model_name,
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
    model_device = next(speech_processor.model.parameters()).device
    if model_device.type != "cuda":
        raise RuntimeError(f"Expected the speech model on CUDA, but it is on {model_device}.")
    print(f"Loaded model '{args.model}' with processor: {config.type}", flush=True)

    for index, (audio_path, output_path) in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] Processing {audio_path.name}", flush=True)
        result = process_audio_file(speech_processor, audio_path, args)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        print(f"[{index}/{len(jobs)}] Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
