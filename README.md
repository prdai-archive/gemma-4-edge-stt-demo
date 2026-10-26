# Gemma 4 edge STT demo

Transcribe a short recording locally with **Gemma 4 E2B**, the smallest Gemma 4 edge model, using Google's LiteRT-LM CPU runtime and mobile quantized weights. No hosted inference API is used.

## Run

Requires Linux or macOS, Python 3.12, [uv](https://docs.astral.sh/uv/), and disk space for the approximately 2.6 GB model plus dependencies. Linux x86_64 is the initial test target.

```sh
uv sync --locked
uv run transcribe.py download
uv run transcribe.py run recordings/my-recording.wav
```

Record a short clip on your phone or computer and copy it into `recordings/`. Use a WAV file of **30 seconds or less**. The demo converts supported audio to mono 16 kHz float WAV before inference. WAV is the baseline; other formats depend on the installed libsndfile build. For a phone recording, convert it first with FFmpeg:

```sh
ffmpeg -i recording.m4a -ac 1 -ar 16000 recordings/my-recording.wav
```

Longer recordings are rejected rather than silently truncated. There is no chunking or speaker diarization.

To try Google's public sample without recording anything:

```sh
mkdir -p recordings
curl -fL https://raw.githubusercontent.com/google-gemma/cookbook/refs/heads/main/apps/sample-data/journal1.wav -o recordings/journal1.wav
uv run transcribe.py run recordings/journal1.wav
```

The sample is from the [Google Gemma cookbook](https://github.com/google-gemma/cookbook). Audio and model files are downloaded separately and are not committed.

The command prints JSON with the transcript, audio duration, model loading time, inference time, real-time factor, and peak process RSS. A real-time factor below 1 means inference took less time than the recording's duration. Peak RSS includes the Python process and native runtime, and is measured across the process lifetime; it is not a cluster memory request or a complete memory profile. Each invocation loads the model again.

```sh
uv run transcribe.py run recordings/my-recording.wav --threads 4 > results/run.json
```

Create `results/` first if needed. Model files, recordings, and results are ignored by Git. The downloader pins the model repository revision; `--model` can select another local copy of the same compatible artifact. Inference can run offline after dependencies and weights are downloaded.

## Scope

This tests whether the mobile model can transcribe recorded speech on local hardware. It does not compare STT models or establish medical transcription accuracy. A healthcare scribe typically turns an encounter recording into a transcript and then draft clinical notes; this demo covers only the transcript step. Use non-sensitive test recordings for evaluation.

See [infrastructure and validation notes](docs/infrastructure.md) for requirements and measured results. OpenChoreo deployment, a web UI, live microphone capture, and clinical note generation are outside this initial demo.

## Development

```sh
uv sync --locked --group dev
uv run ruff check .
uv run ruff format --check .
```

Real model inference is a separate manual check.

## Sources

- [Gemma 4 overview and memory estimates](https://ai.google.dev/gemma/docs/core)
- [Audio support, preprocessing, and transcription prompt](https://ai.google.dev/gemma/docs/capabilities/audio)
- [LiteRT-LM Python API](https://developers.google.com/edge/litert-lm/python)
- [Mobile artifact and quantization details](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
- [Gemma 4 E2B model card and Apache 2.0 license](https://huggingface.co/google/gemma-4-E2B-it)

## CPU model comparison

See [the benchmark instructions](benchmark/README.md) for a public PriMock57 speech subset, CPU runners for Parakeet, Whisper, Moonshine, and Gemma E2B/E4B, and separate accuracy, timing, and memory measurements. Benchmark dependencies are optional.
