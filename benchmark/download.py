import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHISPER_FILES = [
    "config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
    "preprocessor_config.json",
]


def verify(path: Path, expected: str) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}; remove it and retry")
    return digest


def download(name: str, model: dict[str, str]) -> None:
    directory = ROOT / "models"
    directory.mkdir(exist_ok=True)
    if model["runtime"] == "faster-whisper":
        from huggingface_hub import snapshot_download

        destination = directory / model["directory"]
        snapshot_download(
            model["repository"],
            revision=model["revision"],
            local_dir=destination,
            allow_patterns=WHISPER_FILES,
            max_workers=2,
        )
        digest = verify(destination / "model.bin", model["model_bin_sha256"])
        print(f"Verified {name}: {digest}", flush=True)
        return
    destination = directory / model.get("filename", model.get("directory", name) + ".tar.bz2")
    if not destination.exists():
        partial = destination.with_suffix(destination.suffix + ".partial")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "3",
                "--silent",
                "--show-error",
                model["url"],
                "-o",
                str(partial),
            ],
            check=True,
        )
        verify(partial, model["sha256"])
        partial.rename(destination)
    digest = verify(destination, model["sha256"])
    if model["runtime"] == "sherpa-onnx":
        with tarfile.open(destination) as archive:
            archive.extractall(directory, filter="data")
    print(f"Verified {name}: {digest}", flush=True)


def main() -> None:
    models = json.loads((ROOT / "benchmark/models.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    for name in args.models or models:
        if name not in models:
            parser.error(f"Unknown model: {name}")
        download(name, models[name])


if __name__ == "__main__":
    main()
