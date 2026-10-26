from contextlib import ExitStack
from pathlib import Path
from typing import Protocol

import numpy as np

from transcribe import CONTEXT_TOKENS, OUTPUT_TOKENS, PROMPT


class Transcriber(Protocol):
    def decode(self, samples: np.ndarray, sample_rate: int, path: Path) -> str: ...


class SherpaTranscriber:
    def __init__(self, name: str, directory: Path, threads: int) -> None:
        import sherpa_onnx

        common = {"num_threads": threads, "provider": "cpu", "debug": False}
        if name.startswith("parakeet"):
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(directory / "encoder.int8.onnx"),
                decoder=str(directory / "decoder.int8.onnx"),
                joiner=str(directory / "joiner.int8.onnx"),
                tokens=str(directory / "tokens.txt"),
                model_type="nemo_transducer",
                **common,
            )
        else:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
                encoder=str(directory / "encoder_model.ort"),
                decoder=str(directory / "decoder_model_merged.ort"),
                tokens=str(directory / "tokens.txt"),
                **common,
            )

    def decode(self, samples: np.ndarray, sample_rate: int, path: Path) -> str:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()


class GemmaTranscriber:
    def __init__(self, model: Path, threads: int, stack: ExitStack) -> None:
        import litert_lm

        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        self.engine = stack.enter_context(
            litert_lm.Engine(
                str(model),
                backend=litert_lm.Backend.CPU(thread_count=threads),
                audio_backend=litert_lm.Backend.CPU(thread_count=threads),
                max_num_tokens=CONTEXT_TOKENS,
            )
        )

    def decode(self, samples: np.ndarray, sample_rate: int, path: Path) -> str:
        import litert_lm

        with self.engine.create_conversation(
            thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
            sampler_config=litert_lm.SamplerConfig(top_k=1),
            max_output_tokens=OUTPUT_TOKENS,
        ) as conversation:
            response = conversation.send_message(
                litert_lm.Contents.of(
                    PROMPT,
                    litert_lm.Content.AudioFile(absolute_path=str(path.resolve())),
                )
            )
        return "".join(
            item["text"] for item in response.get("content", []) if item.get("type") == "text"
        ).strip()


class WhisperTranscriber:
    def __init__(self, directory: Path, threads: int) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            str(directory),
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            num_workers=1,
            local_files_only=True,
        )

    def decode(self, samples: np.ndarray, sample_rate: int, path: Path) -> str:
        segments, _ = self.model.transcribe(
            samples,
            language="en",
            beam_size=1,
            temperature=0,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
