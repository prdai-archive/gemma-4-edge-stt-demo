import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/primock57-cpu"


def main() -> None:
    summaries = json.loads((RESULTS / "summary.json").read_text())
    environment = json.loads((RESULTS / "environment.json").read_text())
    models = json.loads((ROOT / "benchmark/models.json").read_text())
    dataset = json.loads((ROOT / "benchmark/dataset.json").read_text())
    if len(summaries) != len(models) or not all(item["complete"] for item in summaries):
        raise ValueError("All model runs must complete before publishing the report")
    details = {
        item["model"]: json.loads((RESULTS / f"{item['model']}.json").read_text())
        for item in summaries
    }
    speech = [clip for clip in dataset["clips"] if clip["kind"] == "speech"]
    duration = sum(clip["audio_seconds"] for clip in dataset["clips"])
    rows = [
        "# CPU comparison results",
        "",
        f"Run date: {environment['started_utc'][:10]}.",
        "",
        f"All eight models completed on the local {environment.get('cpu_model', 'CPU')} ({environment['physical_cpus']} cores / {environment['logical_cpus']} logical CPUs, {environment['ram_mib'] / 1024:.1f} GiB RAM visible to the OS), with {environment['threads']} configured inference threads. No GPU or hosted inference was used.",
        "",
        f"Dataset: 24 public PriMock57 speech utterances ({sum(c['audio_seconds'] for c in speech):.3f}s), plus four procedural silence/noise controls; {duration:.3f}s total. Speech clips range from {min(c['audio_seconds'] for c in speech):.3f}s to {max(c['audio_seconds'] for c in speech):.3f}s. Corpus reference length is {summaries[0]['speech_reference_words']} normalized words.",
        "",
        "## Accuracy and warm inference",
        "",
        "WER scores speech only. Decode time totals all 28 clips after one excluded warm-up; model loading is separate. RTF is decode time divided by audio duration. Controls report nonempty outputs, out of four.",
        "",
        "| Model | Speech WER | Decode total (s) | Median clip (s) | RTF | Controls with text |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in sorted(summaries, key=lambda item: item["speech_wer"]):
        rows.append(
            f"| {item['model']} | {item['speech_wer']:.2%} | {item['inference_seconds']:.3f} | {item['median_clip_seconds']:.3f} | {item['real_time_factor']:.3f} | {item['controls_with_text']}/4 |"
        )
    rows.extend(
        [
            "",
            "## Loading and process memory",
            "",
            "Peak RSS below is the greater of the sampled process peak and the worker's recorded high-water RSS. It excludes swapped-out pages and is not a minimum total-RAM requirement. Loading includes runtime/model initialization and depends on existing compilation and filesystem caches.",
            "",
            "| Model | Load (s) | Warm-up (s) | Peak RSS (MiB) | Weights (MiB) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in summaries:
        detail, model = details[item["model"]], models[item["model"]]
        load = next(event["seconds"] for event in detail["events"] if event["event"] == "loaded")
        warmup = next(event["seconds"] for event in detail["events"] if event["event"] == "warmup")
        peak = max(
            item["sampled_peak_rss_mib"],
            max(c.get("peak_process_rss_mib", 0) for c in detail["clips"]),
        )
        files = (
            [ROOT / "models" / model["filename"]]
            if model["runtime"] == "litert-lm"
            else [
                path
                for path in (ROOT / "models" / model["directory"]).rglob("*")
                if path.suffix in [".onnx", ".ort", ".bin"]
            ]
        )
        weight_size = sum(path.stat().st_size for path in files) / 1024**2
        rows.append(
            f"| {item['model']} | {load:.3f} | {warmup:.3f} | {peak:.1f} | {weight_size:.1f} |"
        )
    rows.extend(["", "## Silence/noise output", ""])
    for item in summaries:
        controls = [
            clip
            for clip in details[item["model"]]["clips"]
            if clip["kind"] != "speech" and clip["text"]
        ]
        rows.append(
            f"- {item['model']}: "
            + (
                "; ".join(f"{c['id']}: {json.dumps(c['text'])}" for c in controls)
                or "empty output on all controls"
            )
            + "."
        )
    rows.extend(
        [
            "",
            "## Reference and model outputs for one clinical phrase",
            "",
            "Illustrative difficult clip: `day1_consultation03_patient-u004`. Outputs are compared with the published reference; this example has not been manually adjudicated and is not a clinical-impact score.",
            "",
        ]
    )
    example_id = "day1_consultation03_patient-u004"
    reference = next(c["reference"] for c in dataset["clips"] if c["id"] == example_id)
    rows.append(f"Reference: {reference}")
    rows.append("")
    for item in summaries:
        example = next(c for c in details[item["model"]]["clips"] if c["id"] == example_id)
        rows.append(f"- {item['model']}: {example['text']}")
    rows.extend(
        [
            "",
            "## Limits",
            "",
            "- One small, deterministic subset of four mock consultations, not a clinical validation set. Doctor identities may repeat; word errors on fillers, repetitions, and spelling variants are included. No clinical-impact metric or confidence interval was calculated.",
            "- One measured pass per model, on a busy laptop with other applications running and substantial swap usage. Four configured threads do not reserve four CPU cores. Memory pressure and thermal/scheduling effects limit performance comparisons.",
            "- Different practical runtimes and quantizations: sherpa-onnx INT8/quantized exports, faster-whisper CPU INT8, and LiteRT-LM mobile Gemma. This measures these pipelines, not an architecture-only comparison.",
            "- Gemma uses greedy decoding with the demo's prompt and a fresh conversation per clip. Whisper uses greedy decoding without VAD or vocabulary prompting; its built-in no-speech thresholds remain at defaults.",
            "- Moonshine's successful decoding of the selected >11s clips is specific to sherpa-onnx 2.0.0 and this artifact; no full long-form or streaming evaluation was performed.",
            "- No 30-second boundary sweep, 20-minute recording, diarization, clinical note generation, or concurrent-service throughput was tested.",
            "",
            "## Reproduce and inspect",
            "",
            "See [benchmark instructions](README.md), [dataset selection and references](dataset.json), and [pinned model artifacts](models.json). Committed raw per-clip outputs, timing events, and summary/environment metadata are in [results/](results/). Full scored JSON and stderr remain in `results/primock57-cpu/`. Runtime and dependency versions are locked in the project `uv.lock`.",
            "",
            "Dataset attribution: Papadopoulos Korfiatis, Moramarco, Sarac, and Savkov (2022), [PriMock57](https://github.com/babylonhealth/primock57), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio modifications are utterance cropping and PCM16-to-float conversion; diagnostic silence/noise is separately generated.",
            "",
        ]
    )
    exported = ROOT / "benchmark/results"
    exported.mkdir(exist_ok=True)
    for name in ["environment.json", "summary.json"]:
        (exported / name).write_bytes((RESULTS / name).read_bytes())
    for item in summaries:
        name = item["model"]
        (exported / f"{name}.jsonl").write_bytes((RESULTS / f"{name}.jsonl").read_bytes())
    (ROOT / "benchmark/RESULTS.md").write_text("\n".join(rows))
    print("Wrote benchmark/RESULTS.md")


if __name__ == "__main__":
    main()
