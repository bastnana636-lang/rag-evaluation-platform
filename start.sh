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

# Open the dashboard only after the health endpoint is ready. Production and
# headless environments can disable this with OPEN_BROWSER=false.
read -r CONFIG_HOST CONFIG_PORT CONFIG_OPEN_BROWSER < <(
  "$PYTHON" -c "from src.config import get_settings; s=get_settings(); print(s.api_host, s.api_port, str(s.open_browser).lower())"
)
if [[ "${OPEN_BROWSER:-$CONFIG_OPEN_BROWSER}" == "true" ]]; then
  HOST="${API_HOST:-$CONFIG_HOST}"
  PORT="${API_PORT:-$CONFIG_PORT}"
  ARGS=("$@")
  for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
      --host) HOST="${ARGS[$((i+1))]:-$HOST}" ;;
      --host=*) HOST="${ARGS[$i]#--host=}" ;;
      --port) PORT="${ARGS[$((i+1))]:-$PORT}" ;;
      --port=*) PORT="${ARGS[$i]#--port=}" ;;
    esac
  done
  [[ "$HOST" == "0.0.0.0" ]] && HOST="127.0.0.1"
  URL="http://${HOST}:${PORT}/dashboard"
  (
    for _ in {1..120}; do
      if "$PYTHON" -c \
        "import urllib.request; urllib.request.urlopen('http://${HOST}:${PORT}/api/health', timeout=1)" \
        >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then
          open "$URL"
        elif command -v xdg-open >/dev/null 2>&1; then
          xdg-open "$URL"
        fi
        exit 0
      fi
      sleep 1
    done
  ) &
fi

exec "$PYTHON" run.py serve "$@"
