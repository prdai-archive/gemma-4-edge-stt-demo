from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio import MAX_SECONDS, SAMPLE_RATE, prepare_audio


def test_normalizes_stereo_and_resamples(tmp_path: Path) -> None:
    source, target = tmp_path / "source.wav", tmp_path / "target.wav"
    sf.write(source, np.full((48_000, 2), 0.25), 48_000, subtype="FLOAT")
    assert prepare_audio(source, target) == 1
    samples, rate = sf.read(target)
    assert rate == SAMPLE_RATE
    assert samples.shape == (SAMPLE_RATE,)
    np.testing.assert_allclose(samples, 0.25, atol=1e-6)
    assert sf.info(target).subtype == "FLOAT"


@pytest.mark.parametrize("seconds", [0, MAX_SECONDS + 1])
def test_rejects_invalid_duration(tmp_path: Path, seconds: int) -> None:
    source, target = tmp_path / "source.wav", tmp_path / "target.wav"
    sf.write(source, np.zeros(seconds * SAMPLE_RATE), SAMPLE_RATE)
    with pytest.raises(ValueError, match="Audio must be between"):
        prepare_audio(source, target)
    assert not target.exists()


def test_rejects_non_finite_audio(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    sf.write(source, np.full(SAMPLE_RATE, np.nan), SAMPLE_RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        prepare_audio(source, tmp_path / "target.wav")
