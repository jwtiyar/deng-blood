#!/usr/bin/env python3
"""Minimal offline faster-whisper JSONL stdio worker for deng-blood.

Zero HTTP, zero GUI dependencies. Loads a single ct2-ckb* checkpoint offline
with strict vocabulary validation against Deng's bundled Whisper tokenizer and
emits raw Whisper transcripts (Sorani normalization runs in Blood).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DEFAULT_HOTWORDS = "prompt API commit model chat code file script"


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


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

        return WhisperModel(
            str(checkpoint_path),
            device="cpu",
            compute_type="int8",
            cpu_threads=min(8, os.cpu_count() or 1),
            local_files_only=True,
            files=files,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()

    try:
        model = load_whisper(args.model_dir, args.tokenizer)
        emit({"event": "ready", "model": args.model_dir.resolve().name})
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
