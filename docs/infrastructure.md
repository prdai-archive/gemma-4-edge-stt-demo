# Infrastructure and validation

## Model and runtime

- Model: `litert-community/gemma-4-E2B-it-litert-lm`
- Artifact: `gemma-4-E2B-it.litertlm`
- Revision: `1caa527c1e88b55f046fcd8d2b4265606680663d`
- Runtime: `litert-lm-api==0.18.1`, CPU backend for both audio and text
- Context: 2,048 tokens, with at most 512 output tokens per request
- Input: one recording, at most 30 seconds, normalized to mono 16 kHz float WAV
- Inference: greedy sampling, thinking disabled, fresh conversation per recording

This is the mobile quantized artifact running on desktop Linux, not the full BF16 checkpoint or a phone deployment. The [artifact card](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) describes mixed 2-, 4-, and 8-bit weights and memory-mapped embeddings. The artifact includes audio; do not substitute text-only weights.

## Planning a deployment

Google's [memory table](https://ai.google.dev/gemma/docs/core#gemma-4-inference-memory-requirements) lists E2B at approximately 11.4 GB BF16, 2.9 GB Q4_0, and 1.1 GB mobile. These are model-loading estimates, not a guarantee of total RAM needed for audio inference. The Python process, audio encoder, KV cache, and runtime need additional space. The mobile file is approximately 2.6 GB on disk; file size and resident memory differ because weights can be memory-mapped.

The CPU backend does not require a discrete GPU. CPU generation speed, available RAM, swap pressure, and recording length all affect latency. No universal minimum CPU/RAM or production throughput has been established by this demo.

For OpenChoreo, the eventual deployment would need a container with the Linux runtime, a model volume or download step, and CPU/memory requests based on measured inference. One invocation here handles one recording and reloads the model; a persistent service would need a different lifecycle and concurrency measurements. No cluster deployment or resource limit has been validated.

Self-hosting avoids per-request inference API charges. Hosting, storage, and operations still have costs; this repository has no cloud price estimate.

## Local validation

Before the test suite was removed, four preprocessing tests passed, covering stereo downmixing, resampling, float WAV output, invalid duration, and non-finite audio rejection. Those checks did not test transcription quality.

A real CPU inference run completed on 2026-10-26 using Google's public `journal1.wav` sample. Machine: Intel Core i5-10210U (4 cores / 8 threads), 16 GB installed RAM, Linux x86_64, Python 3.12.3. The machine was already under memory pressure; swap filled during the run. This is a single observation on a busy laptop, not a controlled benchmark.

Command:

```sh
uv run transcribe.py run recordings/journal1.wav
```

[Raw result](journal1-result.json): 10.069 seconds of audio, 15.277 seconds model loading, 19.300 seconds inference, real-time factor 1.917, and peak process RSS 1,511.4 MiB (about 1.48 GiB). Model loading plus inference took 34.577 seconds; preprocessing and process startup add further overhead. No GPU was used. Peak RSS under swap pressure is not a minimum RAM requirement and does not measure swapped-out memory.

Output:

> I woke up at 8:00 today feeling really fresh the morning light was beautiful and I enjoyed a nice cup of coffee

Google's [audio guide](https://ai.google.dev/gemma/docs/capabilities/audio) gives “early today” in the example transcript; this run returned “at 8:00 today.” That mismatch matters for any later medical transcription evaluation. No word error rate was calculated, and this single clip establishes neither healthcare accuracy nor coverage of accents, noisy audio, or overlapping speech.

The downloaded model's SHA-256 was verified against the pinned Hugging Face revision:

```text
181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c
```

The SDK downloader was checked with a metadata-only dry run at the pinned revision. The actual download for this validation used the artifact's public HTTPS URL, followed by the checksum verification above. Full model download through the demo's `download` command, macOS, and offline execution were not separately tested.
