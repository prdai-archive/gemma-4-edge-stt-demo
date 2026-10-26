import argparse
import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from audio import prepare_audio

MODEL_REPO = "litert-community/gemma-4-E2B-it-litert-lm"
MODEL_REVISION = "1caa527c1e88b55f046fcd8d2b4265606680663d"
MODEL_FILENAME = "gemma-4-E2B-it.litertlm"
DEFAULT_MODEL = Path("models") / MODEL_FILENAME
CONTEXT_TOKENS = 2048
OUTPUT_TOKENS = 512
PROMPT = (
    "Transcribe the following speech segment in its original language. "
    "Only output the transcription, with no newlines. "
    "When transcribing numbers, write the digits."
)


def transcribe(source: Path, model: Path, threads: int) -> dict[str, str | float | int]:
    if not model.is_file():
        raise FileNotFoundError(
            f"Model not found: {model}. Run uv run transcribe.py download first."
        )
    import litert_lm

    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
    with TemporaryDirectory(prefix="gemma-stt-") as directory:
        normalized = Path(directory) / "audio.wav"
        duration = prepare_audio(source, normalized)
        started = perf_counter()
        with litert_lm.Engine(
            str(model.resolve()),
            backend=litert_lm.Backend.CPU(thread_count=threads),
            audio_backend=litert_lm.Backend.CPU(thread_count=threads),
            max_num_tokens=CONTEXT_TOKENS,
        ) as engine:
            loaded = perf_counter()
            with engine.create_conversation(
                thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
                sampler_config=litert_lm.SamplerConfig(top_k=1),
                max_output_tokens=OUTPUT_TOKENS,
            ) as conversation:
                response = conversation.send_message(
                    litert_lm.Contents.of(
                        PROMPT,
                        litert_lm.Content.AudioFile(absolute_path=str(normalized)),
                    )
                )
                finished = perf_counter()
    transcript = "".join(
        item["text"] for item in response.get("content", []) if item.get("type") == "text"
    ).strip()
    if not transcript:
        raise RuntimeError("Model returned no transcript")
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "transcript": transcript,
        "model": model.name,
        "runtime": "litert-lm-api 0.18.1",
        "backend": "cpu",
        "threads": threads,
        "audio_seconds": round(duration, 3),
        "model_load_seconds": round(loaded - started, 3),
        "inference_seconds": round(finished - loaded, 3),
        "real_time_factor": round((finished - loaded) / duration, 3),
        "peak_process_rss_mib": round(
            peak_rss / (1024**2 if sys.platform == "darwin" else 1024), 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a short recording locally on CPU")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download the pinned mobile model")
    download.add_argument("--directory", type=Path, default=DEFAULT_MODEL.parent)
    run = commands.add_parser("run")
    run.add_argument("audio", type=Path)
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.command == "download":
            from huggingface_hub import hf_hub_download

            print(
                hf_hub_download(
                    MODEL_REPO, MODEL_FILENAME, revision=MODEL_REVISION, local_dir=args.directory
                )
            )
            return
        if args.threads < 1:
            parser.error("--threads must be positive")
        print(json.dumps(transcribe(args.audio, args.model, args.threads), indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Transcription failed: {error}\n")


if __name__ == "__main__":
    main()
