#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON_BIN:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[ERROR] python3 not found on PATH." >&2
    exit 1
fi

echo "[AetherHound] Using Python: $(command -v "$PY")"
"$PY" cpp/build.py >/dev/null 2>&1 || true
exec "$PY" main.py demo "$@"
