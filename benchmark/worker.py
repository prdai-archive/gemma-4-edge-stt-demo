import argparse
import hashlib
import importlib.metadata
import json
import os
import resource
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import psutil
import soundfile as sf

from benchmark.adapters import GemmaTranscriber, SherpaTranscriber, WhisperTranscriber

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = [
    "sherpa-onnx",
    "litert-lm-api",
    "jiwer",
    "numpy",
    "onnxruntime",
    "faster-whisper",
    "ctranslate2",
]


def emit(record: dict[str, object]) -> None:
    print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()
    models = json.loads((ROOT / "benchmark/models.json").read_text())
    model = models[args.model]
    dataset_path = ROOT / "benchmark/dataset.json"
    clips = json.loads(dataset_path.read_text())["clips"]
    if args.limit > 0:
        clips = clips[: args.limit]
    audio = []
    for clip in clips:
        path = ROOT / clip["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != clip["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {clip['id']}")
        samples, rate = sf.read(path, dtype="float32")
        if samples.ndim != 1 or rate != 16_000:
            raise ValueError(f"Unnormalized audio: {path}")
        audio.append((samples, rate, path))
    emit(
        {
            "event": "environment",
            "model": args.model,
            "threads": args.threads,
            "artifact": model,
            "system_load_average": os.getloadavg(),
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "memory_available_mib": psutil.virtual_memory().available / 1024**2,
            "swap_used_mib": psutil.swap_memory().used / 1024**2,
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        }
    )
    with ExitStack() as stack:
        started = perf_counter()
        if model["runtime"] == "faster-whisper":
            transcriber = WhisperTranscriber(ROOT / "models" / model["directory"], args.threads)
        elif model["runtime"] == "sherpa-onnx":
            transcriber = SherpaTranscriber(
                args.model, ROOT / "models" / model["directory"], args.threads
            )
        else:
            transcriber = GemmaTranscriber(ROOT / "models" / model["filename"], args.threads, stack)
        emit({"event": "loaded", "seconds": perf_counter() - started})
        started = perf_counter()
        transcriber.decode(*audio[0])
        emit({"event": "warmup", "seconds": perf_counter() - started, "clip_id": clips[0]["id"]})
        for clip, source in zip(clips, audio, strict=True):
            started = perf_counter()
            try:
                text = transcriber.decode(*source)
                record = {"event": "clip", "id": clip["id"], "text": text, "status": "ok"}
            except (RuntimeError, ValueError, OSError) as error:
                record = {
                    "event": "clip",
                    "id": clip["id"],
                    "text": "",
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            record["inference_seconds"] = perf_counter() - started
            record["peak_process_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024**2 if sys.platform == "darwin" else 1024
            )
            emit(record)
    emit({"event": "complete", "model": args.model})


if __name__ == "__main__":
    main()
