#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/deng-blood"

need_build=0
if [[ ! -x "$BIN" ]]; then
  need_build=1
elif [[ -n "$(find "$ROOT/app" -type f \( -name '*.blood' -o -name '*.c' -o -name '*.h' \) -newer "$BIN" -print -quit 2>/dev/null)" ]]; then
  need_build=1
elif [[ -f "$ROOT/package.lock" && "$ROOT/package.lock" -nt "$BIN" ]]; then
  need_build=1
fi

if [[ "$need_build" -eq 1 ]]; then
  echo "Building deng-blood..."
  export PATH="$HOME/.blood/bin:$PATH"
  (cd "$ROOT" && blood build deng_blood.main -o deng-blood)
fi

export DENG_ROOT="$ROOT"
cd "$ROOT"
exec "$BIN" "$@"
