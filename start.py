#!/usr/bin/env python3
"""
RAG Evaluation Platform — One-click launcher.
Double-click start.bat, or run:  python start.py [port]
"""

import subprocess, sys, time, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
URL = f"http://localhost:{PORT}/dashboard"

# ── ANSI helpers ─────────────────────────────────
R, G, Y, C, B, N = "\033[91m", "\033[92m", "\033[93m", "\033[96m", "\033[1m", "\033[0m"
OK = f" {G}OK{N}"
def fail(msg):
    print(f"\n{R}[FAIL] {msg}{N}")
    input("Press Enter to exit...")
    sys.exit(1)

# ── Banner ───────────────────────────────────────
print(f"""
{C}╔══════════════════════════════════════════════╗
║{N}     {B}RAG Evaluation Platform{N} 一键启动         {C}║
╚══════════════════════════════════════════════╝{N}
""")

# ── 1. Python ────────────────────────────────────
print(f"[1/5] Python ...{OK}  {sys.version.split()[0]}")

# ── 2. Dependencies ──────────────────────────────
print("[2/5] Dependencies ...", end=" ", flush=True)
pkgs = ["fastapi","uvicorn","sentence_transformers","langchain","httpx","PyMuPDF","faiss-cpu","loguru"]
missing = []
for p in pkgs:
    try:
        __import__({"PyMuPDF":"fitz","faiss-cpu":"faiss"}.get(p, p.replace("-","_")))
    except ImportError:
        missing.append(p)
if missing:
    print(f"{Y}installing...{N}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "python-multipart"], check=True)
print(OK)

# ── 3. Config ────────────────────────────────────
print("[3/5] Config ...", end=" ", flush=True)
env = ROOT / ".env"
if not env.exists():
    fail(".env file missing")
from src.config import get_settings
if not get_settings().deepseek_api_key:
    fail("DEEPSEEK_API_KEY not set in .env")
print(OK)

# ── 4. Data ──────────────────────────────────────
print("[4/5] Data ...", end=" ", flush=True)
idx = ROOT / "data" / "vector_store" / "index.faiss"
if idx.exists():
    print(f"{OK}    (index ready)")
else:
    print(f" {Y}NEW{N}   (will build on 1st run)")

# ── 5. Port ──────────────────────────────────────
print(f"[5/5] Port {PORT} ...", end=" ", flush=True)
result = subprocess.run(["netstat","-ano"], capture_output=True, text=True, timeout=5)
for line in result.stdout.splitlines():
    if f":{PORT} " in line and "LISTENING" in line:
        pid = line.strip().split()[-1]
        print(f" {Y}busy (PID={pid}), freeing...{N}")
        subprocess.run(["taskkill","//PID",pid,"//F"], capture_output=True, timeout=5)
        time.sleep(2)
        break
else:
    print(f" {G}free{N}")

# ── Launch ───────────────────────────────────────
print(f"""
┌──────────────────────────────────────────────────┐
│  {C}Dashboard{N}  {URL}      │
│  {C}API Docs{N}   http://localhost:{PORT}/docs           │
│                                                  │
│  Press {Y}Ctrl+C{N} to stop                            │
└──────────────────────────────────────────────────┘
""")

# Start server in background
server = subprocess.Popen(
    [sys.executable, str(ROOT / "run.py"), "serve", "--port", str(PORT)],
    stdout=sys.stdout, stderr=sys.stderr,
)

# Wait for server to be ready, then open browser
print("  Waiting for server", end="", flush=True)
for _ in range(90):  # up to 90 seconds
    time.sleep(1)
    try:
        import urllib.request
        urllib.request.urlopen(f"http://localhost:{PORT}/api/health", timeout=1)
        print(f"\n  {G}Server ready!{N}  Opening browser...")
        os.startfile(URL)  # most reliable on Windows
        break
    except Exception:
        print(".", end="", flush=True)
else:
    print(f"\n  {Y}Server taking longer than expected.{N}")
    print(f"  Open manually: {URL}")
    os.startfile(URL)

# Wait for server to exit (or user Ctrl+C)
server.wait()

