#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/deng-blood"

if [[ ! -x "$BIN" ]]; then
  echo "Building deng-blood..."
  export PATH="$HOME/.blood/bin:$PATH"
  (cd "$ROOT" && blood build deng_blood.main -o deng-blood)
fi

export DENG_ROOT="$ROOT"
cd "$ROOT"
exec "$BIN" "$@"
