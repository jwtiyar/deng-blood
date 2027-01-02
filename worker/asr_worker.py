#!/usr/bin/env python3
"""Minimal offline ASR JSONL stdio worker for deng-blood.

Supports CTranslate2 directories (faster-whisper), transcribe.cpp GGUF files
(via transcribe-cli), and TinyASR `.tzf` models (via tinyasr-cli). Zero HTTP,
zero GUI dependencies.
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
_TZF_MAGIC = b"TZF"
DEFAULT_TZF_LANG = "ku-Sorani"
_TZF_HEADER_PREFIX_LIMIT = 64 * 1024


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


def _bundled_bin_dirs() -> list[Path]:
    dirs: list[Path] = []
    deng_root = os.environ.get("DENG_ROOT", "").strip()
    if deng_root:
        dirs.append(Path(deng_root) / "bin")
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "bin")
    dirs.append(Path(__file__).resolve().parent.parent / "bin")
    return dirs


def find_tinyasr_cli() -> Path | None:
    env_bin = os.environ.get("DENG_TINYASR_CLI", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    for bdir in _bundled_bin_dirs():
        candidate = bdir / "tinyasr-cli"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("tinyasr-cli")
    if found:
        return Path(found)
    local = Path.home() / ".local" / "bin" / "tinyasr-cli"
    if local.is_file() and os.access(local, os.X_OK):
        return local
    return None


def find_silero_vad(model_path: Path) -> Path | None:
    candidates = [
        *(bdir / "silero_vad.onnx" for bdir in _bundled_bin_dirs()),
        model_path.parent / "silero_vad.onnx",
        model_path.parent.parent / "silero_vad.onnx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def validate_tzf(model_path: Path) -> Path:
    resolved = model_path.resolve(strict=True)
    if resolved.suffix.lower() != ".tzf" or not resolved.is_file():
        raise RuntimeError(f"Expected a regular .tzf file: {model_path}")
    with resolved.open("rb") as fh:
        header = fh.read(4)
    if len(header) < 4 or header[:3] != _TZF_MAGIC or not (ord("1") <= header[3] <= ord("9")):
        raise RuntimeError("Invalid TinyASR header (expected TZF1-TZF9)")
    return resolved


def _tzf7_lang_entries(data: bytes) -> dict[str, str]:
    """Parse lang.* text entries from a bounded TZF7 header prefix."""
    lang: dict[str, str] = {}
    if len(data) < 8 or data[:4] != b"TZF7":
        return lang
    offset = 4
    try:
        (cfg_count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        for _ in range(cfg_count):
            (key_len,) = struct.unpack_from("<H", data, offset)
            offset += 2 + key_len + 4  # key + int32 value
            if offset > len(data):
                return {}
        (text_count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        for _ in range(text_count):
            (key_len,) = struct.unpack_from("<H", data, offset)
            offset += 2
            if offset + key_len > len(data):
                return {}
            key = data[offset : offset + key_len].decode("utf-8")
            offset += key_len
            (val_len,) = struct.unpack_from("<H", data, offset)
            offset += 2
            if offset + val_len > len(data):
                return {}
            value = data[offset : offset + val_len].decode("utf-8")
            offset += val_len
            if key.startswith("lang."):
                lang[key] = value
    except (struct.error, UnicodeDecodeError):
        return {}
    return lang


def detect_tzf_lang(tzf_path: Path) -> str:
    """Detect the tinyasr-cli --lang value from a TZF7 model's text header.

    Falls back to "ku-Sorani" for non-TZF7, truncated, or malformed files.
    """
    try:
        with Path(tzf_path).open("rb") as fh:
            data = fh.read(_TZF_HEADER_PREFIX_LIMIT)
    except OSError:
        return DEFAULT_TZF_LANG
    lang = _tzf7_lang_entries(data)
    return lang.get("lang.1") or lang.get("lang.0") or DEFAULT_TZF_LANG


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
    parser.add_argument("--format", choices=("auto", "ct2", "gguf", "tinyasr"), default="auto")
    args = parser.parse_args()

    model_path = args.model_dir
    suffix = model_path.suffix.lower()
    is_tinyasr = args.format == "tinyasr" or (args.format == "auto" and suffix == ".tzf")
    is_gguf = not is_tinyasr and (
        args.format == "gguf" or (args.format == "auto" and suffix == ".gguf")
    )

    model = None
    gguf_path: Path | None = None
    transcribe_cli: Path | None = None
    tzf_path: Path | None = None
    tinyasr_cli: Path | None = None

    try:
        if is_tinyasr:
            tzf_path = validate_tzf(model_path)
            tinyasr_cli = find_tinyasr_cli()
            if tinyasr_cli is None:
                raise RuntimeError(
                    "TinyASR runtime (tinyasr-cli) not found on PATH or DENG_TINYASR_CLI"
                )
            emit({"event": "ready", "model": tzf_path.stem, "format": "tinyasr"})
        elif is_gguf:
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

        pcm_raw = str(req.get("pcm_path", ""))
        hotwords = DEFAULT_HOTWORDS if req.get("hotwords") else None
        try:
            pcm_path = Path(pcm_raw)
            if (
                not pcm_path.is_absolute()
                or ".." in pcm_path.parts
                or not pcm_path.name.startswith("deng-pcm-")
                or not pcm_path.name.endswith(".f32")
            ):
                raise RuntimeError("Invalid PCM temp path")
            allowed_roots = [Path(tempfile.gettempdir()).resolve()]
            xdg_rt = os.environ.get("XDG_RUNTIME_DIR", "").strip()
            if xdg_rt:
                allowed_roots.append(Path(xdg_rt).resolve())
            parent_resolved = pcm_path.parent.resolve()
            if parent_resolved not in allowed_roots:
                raise RuntimeError("PCM temp path outside allowed runtime directory")
            pfd = os.open(str(pcm_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                max_pcm_bytes = 480000 * 4
                chunks: list[bytes] = []
                total_read = 0
                while True:
                    piece = os.read(pfd, 65536)
                    if not piece:
                        break
                    total_read += len(piece)
                    if total_read > max_pcm_bytes:
                        raise RuntimeError("PCM temp file exceeds maximum duration")
                    chunks.append(piece)
                raw_bytes = b"".join(chunks)
            finally:
                os.close(pfd)
            audio = np.frombuffer(raw_bytes, dtype="<f4")
            started = time.process_time()
            if is_tinyasr:
                assert tzf_path is not None and tinyasr_cli is not None
                fd, wav_name = tempfile.mkstemp(prefix="deng-tinyasr-", suffix=".wav")
                os.close(fd)
                wav_path = Path(wav_name)
                try:
                    write_pcm16_wav(wav_path, audio, sample_rate=16000)
                    argv = [
                        str(tinyasr_cli),
                        "--model",
                        str(tzf_path),
                        "--lang",
                        os.environ.get("DENG_TINYASR_LANG") or detect_tzf_lang(tzf_path),
                    ]
                    vad_path = find_silero_vad(tzf_path)
                    if vad_path is not None:
                        argv.extend(["--vad", str(vad_path)])
                    argv.append(str(wav_path))
                    proc = subprocess.run(
                        argv,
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
                    raise RuntimeError(f"tinyasr-cli failed: {msg}")
                text = extract_transcript_text(proc.stdout)
            elif is_gguf:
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
