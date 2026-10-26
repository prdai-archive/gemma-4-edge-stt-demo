from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample

SAMPLE_RATE = 16_000
MAX_SECONDS = 30


def prepare_audio(source: Path, destination: Path) -> float:
    info = sf.info(source)
    duration = info.frames / info.samplerate
    if not 0 < duration <= MAX_SECONDS:
        raise ValueError(f"Audio must be between 0 and {MAX_SECONDS} seconds; got {duration:.2f}s")
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains non-finite samples")
    if rate != SAMPLE_RATE:
        mono = resample(mono, round(len(mono) * SAMPLE_RATE / rate))
    sf.write(destination, np.clip(mono, -1, 1), SAMPLE_RATE, subtype="FLOAT")
    return duration
