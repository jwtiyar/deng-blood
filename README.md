<p align="center">
  <img src="desktop/deng.png" width="112" alt="Deng app icon">
</p>

# deng-blood

`deng-blood` is a Linux desktop dictation app for Sorani Kurdish (`ckb`) written in Blood `0.0.25`. It uses Blood's GPU-accelerated `pkg/ui` (wgpu on Vulkan, Wayland or X11, HarfBuzz, and FreeType) and PortAudio, with an offline `faster-whisper` JSONL worker.

This is a standalone sibling project. The Qt 6 app at `../deng` is unchanged.

## Screenshots

| Idle — ready to record | Review — check and correct |
|---|---|
| [![Idle take sheet](docs/screenshots/app-idle.png)](docs/screenshots/app-idle.png) | [![Review take sheet](docs/screenshots/app-review.png)](docs/screenshots/app-review.png) |

Rendered headlessly with `--headless-render` (see [Commands](#commands)).

## Architecture

- `app/main.blood` handles CLI flags, checkpoint, Python, and data-directory resolution, headless PNG rendering, offline `--smoke-test`, and the desktop event loop.
- `app/ui.blood` builds the dark Take Sheet UI (`#141210`, `#1e1b16`, `#e5484d`, `#e8b04a`, `#9db88a`), the 64-bar waveform canvas with a 61% playhead, side-by-side right-aligned Sorani review panes (`Noto Naskh Arabic` via HarfBuzz), the word diff strip, the command palette (`Ctrl+K`), and the clear confirmation overlay.
- `app/state.blood` holds the `DengState` state machine, action handlers, and fake services for headless tests.
- `app/text.blood` runs inference-only Sorani Kurdish Unicode normalization and developer-term cleanup.
- `app/diff.blood` computes the word-level LCS diff and formats clock and take labels.
- `app/models.blood` finds the newest valid `ct2-ckb*` checkpoint in `kurdish-asr` and skips broken directories and symlinks.
- `app/samples.blood` exports WAV files (`pkg/audio`) and four-column `metadata.tsv` rows.
- `app/bridge.blood` and `app/native/deng_native.c` provide the POSIX C23 FFI bridge for PortAudio 16 kHz mono capture and playback and the persistent stdio JSONL worker pipe.
- `worker/asr_worker.py` runs offline `faster-whisper` with CTranslate2 (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `language="fa"`, `beam_size=5`, `vad_filter=True`).

## Models

The **AVAILABLE TO DOWNLOAD** section of the Models overlay lists every offline model with one-click download and switching. Descriptions are backed by a held-out WER/CER evaluation (tables and methodology: [Hugging Face `jwtiyar/tinyasr-ckb`](https://huggingface.co/jwtiyar/tinyasr-ckb)).

| Model | Size | Best for |
|---|---|---|
| Whisper Small CKB (`ct2-ckb`) | ~215 MB | Best accuracy on short read speech; slower on CPU. Degrades on long recordings — prefer a TinyASR model for long audio. |
| TinyASR ku (Telegram, baseline) | ~37 MB | Fastest. Best TinyASR for read speech & rare words; can drop short greetings. |
| TinyASR ckb-short (fine-tuned) | ~37 MB | Fastest. Best for very short greetings; some drift on read speech & rare words. |
| TinyASR ku-blend-0.85 (soup) | ~37 MB | Fastest. Best all-rounder for dictation & long audio (lowest WER on 4-minute streams); small read-speech cost. |

Standalone downloads (identical files, no app required):

- `ckb-short.tzf.gz` and `ku-blend-0.85.tzf.gz` — [GitHub release `models-tinyasr-v1`](https://github.com/jwtiyar/deng/releases/tag/models-tinyasr-v1) and [Hugging Face `jwtiyar/tinyasr-ckb`](https://huggingface.co/jwtiyar/tinyasr-ckb)
- `ku.tzf.gz` (unmodified baseline) — [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
- Whisper Small CKB checkpoint (`deng-model-ct2-ckb.zip`) — [GitHub release `model-v3`](https://github.com/jwtiyar/deng/releases/tag/model-v3)

## Prerequisites on Linux

- Blood `0.0.25` at `~/.blood/bin/blood` and Clang 16 or newer (tested with `23.1.5`).
- `wgpu-native` `v29.0.1.1` installed in `/usr/local/include/webgpu/` and `/usr/local/lib/libwgpu_native.so`.
- System libraries `wayland-client`, `xkbcommon`, `xcb`, `xcb-randr`, `harfbuzz`, `fontconfig`, `freetype2`, and `portaudio`.
- Fonts `Geist`, `Geist Mono`, and `Noto Naskh Arabic` installed via fontconfig.
- Offline Python with `faster-whisper`, discovered in order from `DENG_PYTHON`, `../deng/.venv/bin/python`, `../kurdish-asr/.venv/bin/python`, or `/usr/bin/python3`.
- A Sorani CTranslate2 checkpoint under `../kurdish-asr/ct2-ckb*`, or an explicit `--asr-root`, `--model-dir`, or `DENG_ASR_ROOT`.

## Commands

```bash
export PATH="$HOME/.blood/bin:$PATH"

# Lock workspace dependencies on first setup
blood pkg lock

# Run unit and headless UI tests
blood test app/

# Check types, ownership, and lint rules
blood check app/
blood lint app/

# Build the native binary (~1.6 MB)
blood build deng_blood.main -o deng-blood

# Package the Linux AppImage with an external model
./scripts/build-appimage.sh
# Or bundle a checkpoint inside the AppImage:
# ./scripts/build-appimage.sh --with-model /path/to/ct2-ckb

# Launch the desktop app
./scripts/run.sh

# Run the offline ASR worker smoke test
./deng-blood --smoke-test --asr-root /path/to/kurdish-asr

# Render headless GPU screenshots for idle or review state
./deng-blood --headless-render /tmp/deng-blood-idle.png --demo-state idle
./deng-blood --headless-render /tmp/deng-blood-review.png --demo-state review
```

## AppImage packaging

`scripts/build-appimage.sh` builds `dist/deng-blood-linux-x64.AppImage` with these contents:

- `usr/bin/deng-blood` (the Blood binary)
- `usr/lib/libwgpu_native.so` and `usr/lib/libportaudio.so.2`
- `usr/share/fonts/deng-blood/*.ttf` (bundled `Geist`, `Geist Mono`, and `Noto Naskh Arabic`)
- `assets/whisper-multilingual-tokenizer.json`
- `worker/asr-worker/` (headless PyInstaller `faster-whisper`, `ctranslate2`, and `onnxruntime` worker with no Qt or GUI libraries)
- `desktop/deng.png` and `desktop/deng-blood.desktop`

By default the AppImage loads the `ct2-ckb*` model externally. Pass `--with-model <checkpoint_dir>` to bundle a checkpoint inside `models/`. At startup, `deng-blood` resolves the ASR root in this order:

1. `--asr-root <path>` CLI flag, or `--model-dir <checkpoint_dir>` directly.
2. `DENG_ASR_ROOT` environment variable.
3. `$XDG_DATA_HOME/deng/models` if it contains a valid `ct2-ckb*` checkpoint.
4. `~/.local/share/deng/models` if it contains a valid `ct2-ckb*` checkpoint.
5. `<app_root>/models` if bundled with `--with-model`.
6. `../kurdish-asr`.

An AppImage built on a host with a newer `glibc`, such as Arch Linux, requires that `glibc` version or newer on target systems. For wider Ubuntu, Debian, or Fedora compatibility, build the AppImage on an older base image such as `ubuntu-22.04`.

## CLI flags

| Flag | Description |
|---|---|
| `--asr-root <path>` | Directory containing `ct2-ckb*` checkpoints |
| `--model-dir <path>` | Explicit CTranslate2 checkpoint directory |
| `--data-dir <path>` | Sample export directory (default `$XDG_DATA_HOME/deng/my_data`) |
| `--headless-render <png>` | Render one offscreen GPU frame to a PNG and exit |
| `--demo-state idle\|review` | State used with `--headless-render` |
| `--smoke-test` | Start the offline ASR worker, verify `ASR_READY`, and exit |

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+Shift+Space` | Start or stop recording |
| `Ctrl+Shift+P` | Replay last clip |
| `Ctrl+Shift+C` | Copy corrected text |
| `Ctrl+S` | Save sample (`clips/NNNN.wav` and `metadata.tsv`) |
| `Ctrl+Shift+L` | Clear current take with confirmation |
| `Ctrl+Shift+H` | Toggle English dev hotwords |
| `Ctrl+K` | Open command palette |
| `Esc` | Close palette or cancel clear |

## License

Code authored in this repository is licensed under [MIT](LICENSE), copyright 2026 Jutyar Ali Nariman. Bundled fonts keep their upstream licenses.

## Third-Party Licenses & Credits

Full license texts and modification notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (also shipped inside the AppImage under `usr/share/doc/deng-blood/`).

- **[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)** (`tinyasr-cli` runtime) — Apache License 2.0
- **[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)** (`ku.tzf`, plus modified derivatives `ckb-short.tzf` and `ku-blend-0.85.tzf`) — Apache License 2.0. Upstream models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0).
- **[Silero VAD](https://github.com/snakers4/silero-vad)** (`silero_vad.onnx`) — MIT License
- **Whisper Small CKB** (`ct2-ckb`) — fine-tuned CTranslate2 conversion of OpenAI Whisper Small (MIT License)

Inclusion of these components does not imply endorsement by any upstream author or organization.
