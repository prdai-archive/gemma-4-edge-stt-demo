import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from praatio import textgrid

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "babylonhealth/primock57"
REVISION = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"
SAMPLE_RATE = 16_000
CLIPS_PER_TRACK = 3
MIN_SECONDS = 3
MAX_SECONDS = 25
MIN_WORDS = 8
MIN_START_SECONDS = 15


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url: str, destination: Path) -> None:
    if destination.exists():
        return
    partial = destination.with_suffix(destination.suffix + ".partial")
    subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(partial)], check=True)
    partial.rename(destination)


def extract_track(
    stem: str, sources: Path, output: Path
) -> tuple[list[dict[str, object]], dict[str, object]]:
    raw_url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}"
    media_url = f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}"
    pointer, audio, transcript = (
        sources / f"{stem}.lfs",
        sources / f"{stem}.wav",
        sources / f"{stem}.TextGrid",
    )
    fetch(f"{raw_url}/audio/{stem}.wav", pointer)
    fetch(f"{media_url}/audio/{stem}.wav", audio)
    fetch(f"{raw_url}/transcripts/{stem}.TextGrid", transcript)
    expected = next(
        line.removeprefix("oid sha256:")
        for line in pointer.read_text().splitlines()
        if line.startswith("oid sha256:")
    )
    if checksum(audio) != expected:
        raise ValueError(f"Upstream audio checksum mismatch: {stem}")
    grid = textgrid.openTextgrid(str(transcript), includeEmptyIntervals=False)
    tier = grid.getTier(grid.tierNames[0])
    clips = []
    with sf.SoundFile(audio) as stream:
        if stream.samplerate != SAMPLE_RATE or stream.channels != 1:
            raise ValueError(f"Unexpected source audio format: {stem}")
        for index, interval in enumerate(tier.entries):
            start, end, reference = interval
            if not MIN_SECONDS <= end - start <= MAX_SECONDS or start < MIN_START_SECONDS:
                continue
            if len(reference.split()) < MIN_WORDS or "<" in reference:
                continue
            start_frame, end_frame = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
            stream.seek(start_frame)
            samples = stream.read(end_frame - start_frame, dtype="float32")
            path = output / f"{stem}-u{index:03d}.wav"
            sf.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
            clips.append(
                {
                    "id": path.stem,
                    "category": "clinical_conversation",
                    "kind": "speech",
                    "voice": stem.rsplit("_", 1)[1],
                    "source_track": stem,
                    "source_start_seconds": start,
                    "source_end_seconds": end,
                    "reference": reference,
                    "path": str(path.relative_to(ROOT)),
                    "audio_seconds": len(samples) / SAMPLE_RATE,
                    "sha256": checksum(path),
                }
            )
            if len(clips) == CLIPS_PER_TRACK:
                break
    if len(clips) != CLIPS_PER_TRACK:
        raise ValueError(f"Not enough eligible utterances: {stem}")
    source = {
        "track": stem,
        "audio_url": f"{media_url}/audio/{stem}.wav",
        "audio_sha256": expected,
        "transcript_url": f"{raw_url}/transcripts/{stem}.TextGrid",
        "transcript_sha256": checksum(transcript),
    }
    print(f"Extracted {len(clips)} clips from {stem}", flush=True)
    return clips, source


def main() -> None:
    sources, output = ROOT / "recordings/primock57-source", ROOT / "recordings/primock57-24"
    sources.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    fetch(
        f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/LICENSE.md",
        sources / "LICENSE.md",
    )
    clips, source_records = [], []
    for consultation in range(1, 5):
        for speaker in ["doctor", "patient"]:
            selected, source = extract_track(
                f"day1_consultation{consultation:02d}_{speaker}", sources, output
            )
            clips.extend(selected)
            source_records.append(source)
    rng = np.random.default_rng(2318)
    for duration in [3, 12]:
        for kind in ["silence", "noise"]:
            samples = np.zeros(duration * SAMPLE_RATE, dtype=np.float32)
            if kind == "noise":
                samples = rng.normal(0, 0.015, len(samples)).astype(np.float32)
            path = output / f"{kind}-{duration}s.wav"
            sf.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
            clips.append(
                {
                    "id": path.stem,
                    "category": kind,
                    "kind": kind,
                    "voice": None,
                    "reference": "",
                    "path": str(path.relative_to(ROOT)),
                    "audio_seconds": duration,
                    "sha256": checksum(path),
                }
            )
    manifest = {
        "name": "primock57-24-utterances-v1",
        "provenance": "Public PriMock57 human mock consultations",
        "repository": REPOSITORY,
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "attribution": "Papadopoulos Korfiatis, Moramarco, Sarac, and Savkov (2022), PriMock57: A Dataset Of Primary Care Mock Consultations",
        "selection": "First 3 eligible utterances in each doctor/patient track of day1 consultations 01–04; start >=15s, duration 3–25s, >=8 whitespace words, no uncertainty/unintelligibility tags; selected before model evaluation",
        "modifications": "Extracted timestamped utterances without padding; converted PCM16 to float WAV; added four separate generated non-speech controls",
        "sources": source_records,
        "sample_rate": SAMPLE_RATE,
        "noise_seed": 2318,
        "clips": clips,
    }
    (ROOT / "benchmark/dataset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    speech = [clip for clip in clips if clip["kind"] == "speech"]
    print(
        f"Prepared {len(speech)} public speech clips plus 4 controls, {sum(c['audio_seconds'] for c in clips):.1f}s total"
    )


if __name__ == "__main__":
    main()
