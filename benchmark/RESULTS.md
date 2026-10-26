# CPU comparison results

Run date: 2026-10-26.

All eight models completed on the local Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz (4 cores / 8 logical CPUs, 15.1 GiB RAM visible to the OS), with 4 configured inference threads. No GPU or hosted inference was used.

Dataset: 24 public PriMock57 speech utterances (153.728s), plus four procedural silence/noise controls; 183.728s total. Speech clips range from 3.268s to 13.038s. Corpus reference length is 489 normalized words.

## Accuracy and warm inference

WER scores speech only. Decode time totals all 28 clips after one excluded warm-up; model loading is separate. RTF is decode time divided by audio duration. Controls report nonempty outputs, out of four.

| Model | Speech WER | Decode total (s) | Median clip (s) | RTF | Controls with text |
|---|---:|---:|---:|---:|---:|
| parakeet-0.6b-v2 | 10.43% | 32.134 | 0.841 | 0.175 | 0/4 |
| gemma-e2b | 14.93% | 121.191 | 3.804 | 0.660 | 4/4 |
| gemma-e4b | 14.93% | 303.738 | 10.720 | 1.653 | 0/4 |
| parakeet-110m | 18.00% | 10.027 | 0.375 | 0.055 | 0/4 |
| whisper-small.en | 20.45% | 77.256 | 2.699 | 0.420 | 2/4 |
| whisper-base.en | 23.31% | 25.193 | 0.876 | 0.137 | 2/4 |
| moonshine-v2-tiny | 25.56% | 6.279 | 0.189 | 0.034 | 2/4 |
| whisper-tiny.en | 26.99% | 14.215 | 0.507 | 0.077 | 0/4 |

## Loading and process memory

Peak RSS below is the greater of the sampled process peak and the worker's recorded high-water RSS. It excludes swapped-out pages and is not a minimum total-RAM requirement. Loading includes runtime/model initialization and depends on existing compilation and filesystem caches.

| Model | Load (s) | Warm-up (s) | Peak RSS (MiB) | Weights (MiB) |
|---|---:|---:|---:|---:|
| parakeet-110m | 1.260 | 0.240 | 502.3 | 130.2 |
| parakeet-0.6b-v2 | 3.133 | 0.632 | 1065.0 | 630.6 |
| whisper-tiny.en | 0.619 | 0.687 | 336.1 | 72.0 |
| whisper-base.en | 0.560 | 0.811 | 425.0 | 138.5 |
| moonshine-v2-tiny | 0.656 | 0.137 | 255.4 | 41.7 |
| whisper-small.en | 1.313 | 3.431 | 870.4 | 461.1 |
| gemma-e2b | 0.938 | 5.618 | 1537.9 | 2468.2 |
| gemma-e4b | 13.448 | 26.285 | 2931.0 | 3490.0 |

## Silence/noise output

- parakeet-110m: empty output on all controls.
- parakeet-0.6b-v2: empty output on all controls.
- whisper-tiny.en: empty output on all controls.
- whisper-base.en: noise-3s: "You"; silence-12s: "you".
- moonshine-v2-tiny: noise-3s: "You"; noise-12s: "You".
- whisper-small.en: silence-3s: "You"; silence-12s: "you".
- gemma-e2b: silence-3s: "5"; noise-3s: "3"; silence-12s: "Oh"; noise-12s: "18".
- gemma-e4b: empty output on all controls.

## Reference and model outputs for one clinical phrase

Illustrative difficult clip: `day1_consultation03_patient-u004`. Outputs are compared with the published reference; this example has not been manually adjudicated and is not a clinical-impact score.

Reference: My vision blurred. Um, you know, it just

- parakeet-110m: My victim blurred. You know, it's just
- parakeet-0.6b-v2: My fiction blurred. Um, you know, it just
- whisper-tiny.en: my face blads. You know it's just...
- whisper-base.en: my face is blurred. You know it's just...
- moonshine-v2-tiny: My big blood um you know it's just
- whisper-small.en: my fish and blood. You know, it's just...
- gemma-e2b: my test plates um you know it's just
- gemma-e4b: matters to plus um you know it's just

## Limits

- One small, deterministic subset of four mock consultations, not a clinical validation set. Doctor identities may repeat; word errors on fillers, repetitions, and spelling variants are included. No clinical-impact metric or confidence interval was calculated.
- One measured pass per model, on a busy laptop with other applications running and substantial swap usage. Four configured threads do not reserve four CPU cores. Memory pressure and thermal/scheduling effects limit performance comparisons.
- Different practical runtimes and quantizations: sherpa-onnx INT8/quantized exports, faster-whisper CPU INT8, and LiteRT-LM mobile Gemma. This measures these pipelines, not an architecture-only comparison.
- Gemma uses greedy decoding with the demo's prompt and a fresh conversation per clip. Whisper uses greedy decoding without VAD or vocabulary prompting; its built-in no-speech thresholds remain at defaults.
- Moonshine's successful decoding of the selected >11s clips is specific to sherpa-onnx 2.0.0 and this artifact; no full long-form or streaming evaluation was performed.
- No 30-second boundary sweep, 20-minute recording, diarization, clinical note generation, or concurrent-service throughput was tested.

## Reproduce and inspect

See [benchmark instructions](README.md), [dataset selection and references](dataset.json), and [pinned model artifacts](models.json). Committed raw per-clip outputs, timing events, and summary/environment metadata are in [results/](results/). Full scored JSON and stderr remain in `results/primock57-cpu/`. Runtime and dependency versions are locked in the project `uv.lock`.

Dataset attribution: Papadopoulos Korfiatis, Moramarco, Sarac, and Savkov (2022), [PriMock57](https://github.com/babylonhealth/primock57), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio modifications are utterance cropping and PCM16-to-float conversion; diagnostic silence/noise is separately generated.
