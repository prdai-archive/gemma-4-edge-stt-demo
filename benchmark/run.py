import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

import psutil

from benchmark.scoring import score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = [
    "parakeet-110m",
    "parakeet-0.6b-v2",
    "whisper-tiny.en",
    "whisper-base.en",
    "moonshine-v2-tiny",
    "whisper-small.en",
    "gemma-e2b",
    "gemma-e4b",
]
POLL_SECONDS = 0.2
MODEL_TIMEOUT_SECONDS = 1800


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_model(name: str, output: Path, threads: int) -> dict[str, object]:
    env = dict(os.environ)
    for variable in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        env[variable] = str(threads)
    jsonl, stderr = output / f"{name}.jsonl", output / f"{name}.stderr"
    peak_rss = peak_vms = 0
    started = monotonic()
    timed_out = False
    with jsonl.open("w") as stdout, stderr.open("w") as errors:
        process = subprocess.Popen(
            [sys.executable, "-m", "benchmark.worker", name, "--threads", str(threads)],
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=errors,
        )
        monitor = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                memory = monitor.memory_info()
                peak_rss = max(peak_rss, memory.rss)
                peak_vms = max(peak_vms, memory.vms)
            except psutil.NoSuchProcess:
                pass
            if monotonic() - started > MODEL_TIMEOUT_SECONDS:
                timed_out = True
                process.kill()
                break
            sleep(POLL_SECONDS)
        exit_code = process.wait()
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_seconds": monotonic() - started,
        "sampled_peak_rss_mib": peak_rss / 1024**2,
        "sampled_peak_virtual_mib": peak_vms / 1024**2,
    }


def summarize(name: str, output: Path, process: dict[str, object]) -> dict[str, object]:
    records = [json.loads(line) for line in (output / f"{name}.jsonl").read_text().splitlines()]
    clips = json.loads((ROOT / "benchmark/dataset.json").read_text())["clips"]
    predictions = {record["id"]: record for record in records if record["event"] == "clip"}
    details = []
    for clip in clips:
        prediction = predictions.get(clip["id"], {"text": "", "status": "missing"})
        details.append(
            {
                **clip,
                **prediction,
                "score": score(clip["reference"], prediction["text"]),
                "lexical_score": score(clip["reference"], prediction["text"], False),
            }
        )
    speech = [clip for clip in details if clip["kind"] == "speech"]
    controls = [clip for clip in details if clip["kind"] != "speech"]
    errors = sum(
        clip["score"][key]
        for clip in speech
        for key in ["substitutions", "insertions", "deletions"]
    )
    words = sum(clip["score"]["reference_words"] for clip in speech)
    lexical_errors = sum(
        clip["lexical_score"][key]
        for clip in speech
        for key in ["substitutions", "insertions", "deletions"]
    )
    completed = [clip for clip in details if clip["status"] == "ok"]
    elapsed = sum(clip.get("inference_seconds", 0) for clip in completed)
    seconds = sum(clip["audio_seconds"] for clip in completed)
    summary = {
        "model": name,
        **process,
        "complete": process["exit_code"] == 0 and any(r["event"] == "complete" for r in records),
        "completed_clips": len(completed),
        "expected_clips": len(clips),
        "speech_wer": errors / words,
        "speech_lexical_wer": lexical_errors / words,
        "speech_word_errors": errors,
        "speech_reference_words": words,
        "controls_with_text": sum(bool(clip["text"]) for clip in controls),
        "control_count": len(controls),
        "inference_seconds": elapsed,
        "median_clip_seconds": statistics.median([clip["inference_seconds"] for clip in completed])
        if completed
        else None,
        "real_time_factor": elapsed / seconds if seconds else None,
        "events": [r for r in records if r["event"] != "clip"],
        "clips": details,
    }
    (output / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key not in ["clips", "events"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/primock57-cpu")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_path = ROOT / "benchmark/dataset.json"
    dataset = json.loads(dataset_path.read_text())
    metadata = {
        "dataset_name": dataset["name"],
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "started_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "cpu_model": cpu_name(),
        "threads": args.threads,
        "ram_mib": psutil.virtual_memory().total / 1024**2,
        "memory_available_mib": psutil.virtual_memory().available / 1024**2,
        "swap_used_mib": psutil.swap_memory().used / 1024**2,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summaries = []
    for name in args.models:
        print(f"START {name}", flush=True)
        process = run_model(name, args.output, args.threads)
        summary = summarize(name, args.output, process)
        summaries.append(summary)
        (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
