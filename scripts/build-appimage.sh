#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/deng-blood-linux-x64.AppImage"
MODEL_DIR=""
PYINSTALLER="${DENG_PYINSTALLER:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      OUT="$2"
      shift 2
      ;;
    --with-model)
      MODEL_DIR="$2"
      shift 2
      ;;
    --pyinstaller)
      PYINSTALLER="$2"
      shift 2
      ;;
    *)
      echo "Unknown flag: $1" >&2
      echo "Usage: $0 [--output <path>] [--with-model <checkpoint_dir>] [--pyinstaller <path>]" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PYINSTALLER" ]]; then
  for candidate in \
    "$ROOT/../deng/.venv/bin/pyinstaller" \
    "$ROOT/../kurdish-asr/.venv/bin/pyinstaller" \
    "$(command -v pyinstaller || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      PYINSTALLER="$candidate"
      break
    fi
  done
fi

if [[ -z "$PYINSTALLER" || ! -x "$PYINSTALLER" ]]; then
  echo "error: pyinstaller not found (pass --pyinstaller or set DENG_PYINSTALLER)" >&2
  exit 1
fi

export PATH="$HOME/.blood/bin:$PATH"

echo "[1/5] Building deng-blood binary..."
(cd "$ROOT" && blood build deng_blood.main -o deng-blood)

echo "[2/5] Freezing headless ASR worker with $PYINSTALLER..."
rm -rf "$ROOT/build/worker-dist" "$ROOT/build/worker-work"
"$PYINSTALLER" "$ROOT/worker/asr_worker.spec" \
  --noconfirm \
  --distpath "$ROOT/build/worker-dist" \
  --workpath "$ROOT/build/worker-work"

echo "[3/5] Staging AppDir..."
APPDIR="$ROOT/build/AppDir"
rm -rf "$APPDIR"
mkdir -p \
  "$APPDIR/usr/bin" \
  "$APPDIR/usr/lib" \
  "$APPDIR/usr/share/fonts/deng-blood" \
  "$APPDIR/assets" \
  "$APPDIR/worker"

cp "$ROOT/deng-blood" "$APPDIR/usr/bin/deng-blood"
chmod 755 "$APPDIR/usr/bin/deng-blood"

WGPU_SO=""
for candidate in /usr/local/lib/libwgpu_native.so /usr/lib/libwgpu_native.so /usr/lib/x86_64-linux-gnu/libwgpu_native.so; do
  if [[ -e "$candidate" ]]; then
    WGPU_SO="$candidate"
    break
  fi
done
if [[ -z "$WGPU_SO" ]]; then
  echo "error: libwgpu_native.so not found" >&2
  exit 1
fi
cp -L "$WGPU_SO" "$APPDIR/usr/lib/libwgpu_native.so"

PA_SO=""
for candidate in /usr/lib/libportaudio.so.2 /usr/lib/x86_64-linux-gnu/libportaudio.so.2 /usr/lib64/libportaudio.so.2; do
  if [[ -e "$candidate" ]]; then
    PA_SO="$candidate"
    break
  fi
done
if [[ -z "$PA_SO" ]]; then
  echo "error: libportaudio.so.2 not found" >&2
  exit 1
fi
cp -L "$PA_SO" "$APPDIR/usr/lib/libportaudio.so.2"

cp "$ROOT/assets/fonts/"*.ttf "$APPDIR/usr/share/fonts/deng-blood/"
cp "$ROOT/assets/whisper-multilingual-tokenizer.json" "$APPDIR/assets/whisper-multilingual-tokenizer.json"
cp -a "$ROOT/build/worker-dist/asr-worker" "$APPDIR/worker/asr-worker"
mkdir -p "$APPDIR/usr/share/doc/deng-blood"
cp "$ROOT/LICENSE" "$APPDIR/usr/share/doc/deng-blood/LICENSE"
if [[ -f "$ROOT/THIRD_PARTY_NOTICES.md" ]]; then
  cp "$ROOT/THIRD_PARTY_NOTICES.md" "$APPDIR/usr/share/doc/deng-blood/THIRD_PARTY_NOTICES.md"
fi

TINYASR_BIN="${DENG_TINYASR_CLI:-}"
if [[ -z "$TINYASR_BIN" ]]; then
  for candidate in "$ROOT/build/tinyasr/tinyasr-cli" "$(command -v tinyasr-cli || true)" "$HOME/.local/bin/tinyasr-cli"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      TINYASR_BIN="$candidate"
      break
    fi
  done
fi
if [[ -n "$TINYASR_BIN" && -x "$TINYASR_BIN" ]]; then
  mkdir -p "$APPDIR/bin"
  cp "$TINYASR_BIN" "$APPDIR/bin/tinyasr-cli"
  chmod 755 "$APPDIR/bin/tinyasr-cli"
  echo "Bundled tinyasr-cli: $TINYASR_BIN"
fi
for vad_candidate in "$ROOT/build/tinyasr/silero_vad.onnx" "$HOME/.local/share/deng/models/tinyasr-ku/silero_vad.onnx"; do
  if [[ -f "$vad_candidate" ]]; then
    mkdir -p "$APPDIR/bin"
    cp "$vad_candidate" "$APPDIR/bin/silero_vad.onnx"
    echo "Bundled silero_vad.onnx: $vad_candidate"
    break
  fi
done

if [[ -n "$MODEL_DIR" ]]; then
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "error: --with-model directory not found: $MODEL_DIR" >&2
    exit 1
  fi
  MODEL_NAME="$(basename "$MODEL_DIR")"
  mkdir -p "$APPDIR/models"
  cp -a "$MODEL_DIR" "$APPDIR/models/$MODEL_NAME"
  echo "Bundled model: $MODEL_NAME"
fi

cp "$ROOT/desktop/deng.png" "$APPDIR/deng.png"
ln -sf deng.png "$APPDIR/.DirIcon"
cp "$ROOT/desktop/deng-blood.desktop" "$APPDIR/deng-blood.desktop"

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
set -eu
HERE="$(dirname "$(readlink -f "$0")")"
export APPDIR="$HERE"
export DENG_ROOT="$HERE"
export LD_LIBRARY_PATH="$HERE/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_DATA_DIRS="$HERE/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
exec "$HERE/usr/bin/deng-blood" "$@"
EOF
chmod 755 "$APPDIR/AppRun"

echo "[4/5] Locating appimagetool..."
APPIMAGETOOL="${APPIMAGETOOL:-}"
if [[ -z "$APPIMAGETOOL" ]]; then
  if command -v appimagetool >/dev/null 2>&1; then
    APPIMAGETOOL="$(command -v appimagetool)"
  else
    APPIMAGETOOL="$ROOT/.cache/appimagetool-x86_64.AppImage"
    if [[ ! -x "$APPIMAGETOOL" ]]; then
      mkdir -p "$ROOT/.cache"
      curl -fL --retry 3 -o "$APPIMAGETOOL" \
        "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
      echo "e8c1169c4af66c3184d7ee110713d4be04befe671fa358e2c1591ee840553b03  $APPIMAGETOOL" | sha256sum -c -
      chmod 755 "$APPIMAGETOOL"
    fi
  fi
fi

echo "[5/5] Packing AppImage -> $OUT..."
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run --no-appstream "$APPDIR" "$OUT"
ls -lh "$OUT"
