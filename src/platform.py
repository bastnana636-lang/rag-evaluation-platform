import os
import shutil
import signal
import subprocess
import time
import webbrowser
from pathlib import Path


def get_python_command():
    """Return a Python executable that works on macOS/Linux/Windows."""
    env_override = os.environ.get("PYTHON_BIN")
    if env_override:
        return env_override

    for candidate in ("python3", "python"):
        if shutil.which(candidate):
            return candidate
    return "python"


def find_listening_pid(port):
    """Return the PID listening on the given TCP port if one exists."""
    lsof = shutil.which("lsof")
    if not lsof:
        return None

    result = subprocess.run(
        [lsof, "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode != 0:
        return None

    for line in result.stdout.splitlines():
        pid = line.strip()
        if pid.isdigit():
            return int(pid)
    return None


def free_port(port):
    """Best-effort to release a listening port for reuse."""
    pid = find_listening_pid(port)
    if pid is None:
        return False

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    time.sleep(1)
    return True


def ensure_virtualenv(project_root, python_cmd="python3"):
    """Create a local .venv in the project root if it is missing."""
    root = Path(project_root).resolve()
    venv_dir = root / ".venv"
    executable = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    if executable.exists():
        return str(executable)

    subprocess.run([python_cmd, "-m", "venv", str(venv_dir)], check=True)
    if not executable.exists():
        raise FileNotFoundError(f"Virtual environment executable not found: {executable}")
    return str(executable)


def open_browser(url):
    """Open a URL using the platform-default browser."""
    return webbrowser.open(url)
