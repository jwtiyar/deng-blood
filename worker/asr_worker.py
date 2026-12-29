#!/usr/bin/env python3
"""Minimal offline ASR JSONL stdio worker for deng-blood.

Supports CTranslate2 directories (faster-whisper) and transcribe.cpp GGUF files
(via transcribe-cli). Zero HTTP, zero GUI dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import ExitStack
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DEFAULT_HOTWORDS = "prompt API commit model chat code file script"
_GGUF_MAGIC = b"GGUF"


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def find_transcribe_cli() -> Path | None:
    env_bin = os.environ.get("DENG_TRANSCRIBE_CLI", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("transcribe-cli")
    if found:
        return Path(found)
    local = Path.home() / ".local" / "bin" / "transcribe-cli"
    if local.is_file() and os.access(local, os.X_OK):
        return local
    return None


def validate_gguf(model_path: Path) -> Path:
    resolved = model_path.resolve(strict=True)
    if resolved.suffix.lower() != ".gguf" or not resolved.is_file():
        raise RuntimeError(f"Expected a regular .gguf file: {model_path}")
    with resolved.open("rb") as fh:
        header = fh.read(16)
    if len(header) < 16 or header[:4] != _GGUF_MAGIC:
        raise RuntimeError("Invalid GGUF header (expected transcribe.cpp GGUF v2/v3)")
    version = struct.unpack_from("<I", header, 4)[0]
    tensors = struct.unpack_from("<Q", header, 8)[0]
    if version not in (2, 3) or tensors == 0:
        raise RuntimeError(f"Unsupported GGUF metadata (version={version}, tensors={tensors})")
    return resolved


def extract_transcript_text(stdout: str) -> str:
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("text:"):
            return stripped[5:].strip()
    return stdout.strip()


def write_pcm16_wav(path: Path, audio, sample_rate: int = 16000) -> None:
    import numpy as np

    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm16.tobytes())


def load_whisper(checkpoint_path: Path, tokenizer_asset: Path):
    from faster_whisper import WhisperModel

    checkpoint_path = checkpoint_path.resolve(strict=True)
    tokenizer_file = checkpoint_path / "tokenizer.json"
    if tokenizer_file.is_symlink():
        raise RuntimeError("Checkpoint tokenizer.json must be a regular local file")

    with ExitStack() as stack:
        files = None
        if not tokenizer_file.is_file():
            if tokenizer_asset.is_symlink() or not tokenizer_asset.is_file():
                raise RuntimeError("Bundled tokenizer asset is unavailable")
            payload = tokenizer_asset.read_bytes()
            import tokenizers

            actual = tokenizers.Tokenizer.from_buffer(payload).get_vocab()
            expected = json.loads(
                (checkpoint_path / "vocabulary.json").read_text(encoding="utf-8")
            )
            if (
                not isinstance(expected, list)
                or len(expected) != len(actual)
                or any(
                    not isinstance(token, str) or actual.get(token) != index
                    for index, token in enumerate(expected)
                )
            ):
                raise RuntimeError(
                    "Checkpoint vocabulary does not match bundled tokenizer"
                )
            files = {
                name: stack.enter_context((checkpoint_path / name).open("rb"))
                for name in ("config.json", "model.bin", "vocabulary.json")
            }
            files["tokenizer.json"] = payload

        cpu_threads = min(8, os.cpu_count() or 1)
        try:
            import ctranslate2

            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False

        if has_cuda:
            try:
                return WhisperModel(
                    str(checkpoint_path),
                    device="cuda",
                    compute_type="int8_float16",
                    local_files_only=True,
                    files=files,
                )
            except Exception:
                for fh in (files or {}).values():
                    if hasattr(fh, "seek"):
                        fh.seek(0)

        return WhisperModel(
            str(checkpoint_path),
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            local_files_only=True,
            files=files,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--format", choices=("auto", "ct2", "gguf"), default="auto")
    args = parser.parse_args()

    model_path = args.model_dir
    is_gguf = args.format == "gguf" or (
        args.format == "auto" and model_path.suffix.lower() == ".gguf"
    )

    model = None
    gguf_path: Path | None = None
    transcribe_cli: Path | None = None

    try:
        if is_gguf:
            gguf_path = validate_gguf(model_path)
            transcribe_cli = find_transcribe_cli()
            if transcribe_cli is None:
                raise RuntimeError(
                    "GGUF runtime (transcribe-cli) not found on PATH or DENG_TRANSCRIBE_CLI"
                )
            emit({"event": "ready", "model": gguf_path.stem, "format": "gguf"})
        else:
            model = load_whisper(model_path, args.tokenizer)
            emit({"event": "ready", "model": model_path.resolve().name, "format": "ct2"})
    except Exception as exc:
        emit({"event": "error", "message": f"Model load failed: {exc}"})
        return 1

    import numpy as np

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            emit({"event": "error", "message": f"Invalid request: {exc}"})
            continue

        cmd = req.get("cmd")
        if cmd == "quit":
            return 0
        if cmd != "transcribe":
            emit({"event": "error", "message": f"Unknown command: {cmd}"})
            continue

        pcm_path = Path(req.get("pcm_path", ""))
        hotwords = DEFAULT_HOTWORDS if req.get("hotwords") else None
        try:
            raw_bytes = pcm_path.read_bytes()
            audio = np.frombuffer(raw_bytes, dtype="<f4")
            started = time.process_time()
            if is_gguf:
                assert gguf_path is not None and transcribe_cli is not None
                fd, wav_name = tempfile.mkstemp(prefix="deng-gguf-", suffix=".wav")
                os.close(fd)
                wav_path = Path(wav_name)
                try:
                    write_pcm16_wav(wav_path, audio, sample_rate=16000)
                    proc = subprocess.run(
                        [
                            str(transcribe_cli),
                            "--model",
                            str(gguf_path),
                            "-l",
                            "fa",
                            "--timestamps",
                            "none",
                            str(wav_path),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                finally:
                    wav_path.unlink(missing_ok=True)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout).strip().splitlines()
                    msg = detail[-1] if detail else f"exit code {proc.returncode}"
                    raise RuntimeError(f"transcribe-cli failed: {msg}")
                text = extract_transcript_text(proc.stdout)
            else:
                kwargs = {
                    "language": "fa",
                    "beam_size": 5,
                    "vad_filter": True,
                    "condition_on_previous_text": False,
                }
                if hotwords:
                    kwargs["hotwords"] = hotwords
                segments, _info = model.transcribe(audio, **kwargs)
                text = " ".join(seg.text for seg in segments).strip()
            cpu_ms = int((time.process_time() - started) * 1000)
            emit({"event": "result", "text": text, "cpu_ms": cpu_ms})
        except Exception as exc:
            emit({"event": "error", "message": f"Transcription failed: {exc}"})
        finally:
            try:
                if pcm_path.exists():
                    pcm_path.unlink()
            except OSError:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
