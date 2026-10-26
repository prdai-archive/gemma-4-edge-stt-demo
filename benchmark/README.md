# CPU STT comparison

This compares Parakeet, Whisper, Moonshine v2, and the Gemma 4 E2B and E4B mobile models on local CPU using public PriMock57 recordings.

## Dataset

`dataset.json` records 24 utterances from [PriMock57](https://github.com/babylonhealth/primock57), a public corpus of mock primary-care consultations with human speech and manual utterance-level transcripts.

Selection is fixed before model evaluation: use day 1 consultations 01–04, doctor and patient tracks; take the first three eligible utterances from each track. Eligibility is start time at least 15 seconds, duration 3–25 seconds, at least eight whitespace-separated words, and no uncertainty/unintelligibility markup. Extract the annotated interval without padding. This gives 24 speech clips across eight speaker tracks; doctor identities may repeat across consultations. No clips are selected based on recognition results.

The audio is already mono 16 kHz. Extraction converts PCM16 to float WAV without resampling. Every worker verifies clip SHA-256 hashes, and all models receive the same samples. Original audio is verified against its upstream Git LFS SHA-256. Source revision, timestamps, reference transcripts, selection rule, and source hashes are recorded in the manifest. Utterance boundaries and manual reference conventions can affect measured accuracy.

Four additional procedural diagnostics use 3- and 12-second silence and seeded white noise. These are not part of PriMock57 and are scored separately from speech. No locally generated TTS is used in the main comparison.

Attribution: Alex Papadopoulos Korfiatis, Francesco Moramarco, Radmila Sarac, and Aleksandar Savkov (2022), *PriMock57: A Dataset Of Primary Care Mock Consultations*. Original dataset: https://github.com/babylonhealth/primock57, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: timestamp-based cropping and PCM16-to-float WAV conversion. The source license is downloaded with the recordings. Audio and complete source recordings stay outside Git.

## Models and decoding

- Parakeet 110M and 0.6B v2: sherpa-onnx INT8 transducer exports, CPU, greedy search.
- Whisper tiny.en, base.en, and small.en: faster-whisper/CTranslate2, CPU INT8, beam size 1, temperature 0, no previous-text conditioning, no vocabulary prompt or VAD.
- Moonshine v2 tiny: sherpa-onnx quantized 2026-02-27 export, CPU, greedy search. Empty results and native runtime errors remain visible in the raw logs.
- Gemma E2B and E4B: mobile LiteRT-LM artifacts, CPU audio and decoder backends, 2,048 context tokens, 512 output tokens, greedy sampling, thinking disabled. A fresh conversation is created for every clip, using the demo's transcription prompt.

Artifact revisions, URLs, and checksums are recorded in the manifests. These choices compare practical CPU pipelines, not architectures under identical numerical precision.

## Measurements

Each model runs in a separate process, sequentially, with four configured CPU threads. Audio loading and checksum verification happen before model loading. One warm-up on the first speech clip is excluded from measured clips. Every clip is then decoded once; there are no repeated trials or confidence intervals.

- Model loading time includes runtime import/initialization and model setup. Existing LiteRT compilation caches can affect it.
- Warm inference time surrounds the full decode, including feature extraction and text generation. Gemma also reads the same WAV through its audio-file API; the other runtimes consume preloaded samples.
- Faster-whisper results are fully consumed inside the timer, since transcription is lazy.
- Real-time factor is total measured decode seconds divided by the completed clips' audio duration. Below 1 is faster than real time.
- Peak RSS is sampled every 200 ms, with the worker's native process high-water RSS also recorded per clip. This is process resident memory, not total model memory including swapped-out pages.
- The environment records RAM availability, swap use, runtime versions, and thread settings. Other laptop applications remain running; this is not an isolated performance lab.

Speech WER uses the corpus sum of substitutions, deletions, and insertions divided by reference words. Scoring lowercases text, expands digit-form numbers using `num2words`, replaces punctuation with spaces, and collapses whitespace. For example, `5` and `five` match, but different numbers still count as errors. A second lexical WER omits number expansion. Fillers, repeated words, self-corrections, contractions, and spelling variants can still contribute errors; this is not a clinical-impact score. Raw references and predictions are retained for inspection.

Silence/noise controls are scored separately as the number of clips producing nonempty text. Nonempty text can be an invented transcript or a model response about silence; inspect the actual output. Empty speech predictions count as deletions. Missing/error clips are retained with empty predictions and explicit status; incomplete runs must not be interpreted as fully measured rankings. Each model has a 30-minute process timeout.

## Run

From the repository root:

```sh
uv sync --locked --group benchmark
uv run --group benchmark python -m benchmark.dataset
uv run --group benchmark python -m benchmark.download
uv run --group benchmark python -m benchmark.run --threads 4
```

The downloader verifies pinned artifact checksums before inference. Downloading and running every model requires several GB of free disk space. Models, audio, and raw results are ignored by Git. Benchmark packages are in the optional `benchmark` dependency group; the demo's default runtime remains separate.

Raw per-model JSONL, stderr, scored JSON, environment metadata, and the aggregate `summary.json` are written to `results/primock57-cpu/`. A model can be selected with `--models parakeet-110m`; use a distinct `--output` directory for each new run because existing files are overwritten.

Generate the report and export compact raw outputs for review after all models finish:

```sh
uv run --group benchmark python -m benchmark.report
```

See [the completed CPU results](RESULTS.md). The exported `benchmark/results/` files contain this measured run; fresh run files go to `results/primock57-cpu/`.
