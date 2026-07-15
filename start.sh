#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
# RAG Evaluation Platform — 一键启动
#   在 macOS/Linux 终端执行: bash start.sh [端口号]
# ═══════════════════════════════════════════════════════════════
set -eu

cd "$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8000}"

R='\033[0;31m'; G='\033[0;32m'; Y='\033[0;33m'
C='\033[0;36m'; B='\033[1m';   N='\033[0m'

die() { echo -e "${R}[ERROR]${N} $1" >&2; exit 1; }

echo ""
echo -e "${C}╔══════════════════════════════════════════════╗${N}"
echo -e "${C}║${N}     ${B}RAG Evaluation Platform${N} 一键启动         ${C}║${N}"
echo -e "${C}╚══════════════════════════════════════════════╝${N}"
echo ""

# ── 1. Python ────────────────────────────────────
echo -n "[1/5] Python ..."
PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    die "Python not found. Install Python 3.11+"
fi
if [ ! -x ".venv/bin/python" ] && [ ! -x ".venv/Scripts/python.exe" ]; then
    echo -n "(create .venv)"
    $PYTHON_BIN -m venv .venv
fi
PYVER=$($PYTHON_BIN -c 'import sys;print(sys.version_info.major)')
echo -e " ${G}v${PYVER} OK${N}"

# ── 2. Dependencies (pip show = instant, no slow imports) ─
echo -n "[2/5] Dependencies ..."
MISSING=""
for pkg in fastapi uvicorn sentence-transformers langchain httpx PyMuPDF faiss-cpu loguru; do
    $PYTHON_BIN -m pip show "$pkg" >/dev/null 2>&1 || MISSING="$MISSING $pkg"
done
if [ -n "$MISSING" ]; then
    echo -e " ${Y}installing...${N}"
    $PYTHON_BIN -m pip install -r requirements.txt -q
    $PYTHON_BIN -m pip install einops python-multipart -q
fi
echo -e " ${G}OK${N}"

# ── 3. Config ────────────────────────────────────
echo -n "[3/5] Config ..."
test -f ".env" || die ".env missing"
KEY=$($PYTHON_BIN -c "from src.config import get_settings;print(get_settings().deepseek_api_key or '')")
test -n "$KEY" || die "DEEPSEEK_API_KEY not set in .env"
echo -e " ${G}OK${N}"

# ── 4. Data ──────────────────────────────────────
echo -n "[4/5] Data ..."
if $PYTHON_BIN -c "from pathlib import Path;exit(0 if Path('data/vector_store/index.faiss').exists() else 1)"; then
    echo -e " ${G}OK${N}    (index ready)"
else
    echo -e " ${Y}NEW${N}   (will build on first run)"
fi

# ── 5. Port ──────────────────────────────────────
echo -n "[5/5] Port $PORT ..."
PID=""
if command -v lsof >/dev/null 2>&1; then
    PID=$(lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true)
fi
if [ -n "${PID:-}" ] && [ "$PID" != "0" ]; then
    echo -e " ${Y}busy (PID=$PID), freeing...${N}"
    kill "$PID" >/dev/null 2>&1 || true
    sleep 2
else
    echo -e " ${G}free${N}"
fi

# ── Launch ───────────────────────────────────────
echo ""
echo -e "┌──────────────────────────────────────────────────┐"
echo -e "│  ${C}Dashboard${N}  http://localhost:$PORT/dashboard      │"
echo -e "│  ${C}API Docs${N}   http://localhost:$PORT/docs           │"
echo -e "│                                                  │"
echo -e "│  Press ${Y}Ctrl+C${N} to stop                            │"
echo -e "└──────────────────────────────────────────────────┘"
echo ""

# Open browser after server is ready (model loads in ~14s)
(
    sleep 35
    python -c "import webbrowser;webbrowser.open('http://localhost:$PORT/dashboard')" 2>/dev/null || true
) &

$PYTHON_BIN run.py serve --port "$PORT"
