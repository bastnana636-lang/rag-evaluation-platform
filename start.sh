#!/usr/bin/env bash
# RAG Evaluation Platform — single application entry point.
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Error: project environment is not initialized." >&2
  echo "Run './scripts/setup.sh' once, then run './start.sh'." >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$PYTHON" run.py serve "$@"
