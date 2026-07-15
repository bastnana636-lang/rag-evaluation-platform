"""Persistent runtime primitives for reproducible experiments and background jobs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, resolve_path


DB_PATH = resolve_path("data/runtime.sqlite3")
_LOCK = threading.RLock()
_DOC_HASH_CACHE: dict[str, tuple[tuple, str]] = {}


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def document_fingerprint(directory: str | Path) -> str:
    root = Path(directory)
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    signature = tuple((str(path.relative_to(root)), path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
    cache_key = str(root.resolve())
    cached = _DOC_HASH_CACHE.get(cache_key)
    if cached and cached[0] == signature:
        return cached[1]
    files = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append((str(path.relative_to(root)), digest))
    fingerprint = stable_hash(files)
    _DOC_HASH_CACHE[cache_key] = (signature, fingerprint)
    return fingerprint


class PersistentCache:
    def __init__(self) -> None:
        with _connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(namespace TEXT, key TEXT, value TEXT, created_at REAL, "
                "PRIMARY KEY(namespace, key))"
            )

    def get(self, namespace: str, key: str) -> Any | None:
        with _connect() as conn:
            row = conn.execute(
                "SELECT value FROM cache WHERE namespace=? AND key=?", (namespace, key)
            ).fetchone()
        return json.loads(row["value"]) if row else None

    def set(self, namespace: str, key: str, value: Any) -> None:
        with _LOCK, _connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache(namespace,key,value,created_at) VALUES(?,?,?,?)",
                (namespace, key, json.dumps(value, ensure_ascii=False), time.time()),
            )


class JobStore:
    TERMINAL = {"completed", "failed", "cancelled"}

    def __init__(self) -> None:
        with _connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS jobs ("
                "id TEXT PRIMARY KEY, kind TEXT, status TEXT, progress REAL, message TEXT, "
                "request TEXT, result TEXT, error TEXT, cancel_requested INTEGER DEFAULT 0, "
                "created_at REAL, updated_at REAL)"
            )
            conn.execute(
                "UPDATE jobs SET status='interrupted', message='process restarted' "
                "WHERE status IN ('queued','running')"
            )

    def create(self, kind: str, request: dict) -> str:
        job_id = uuid.uuid4().hex
        now = time.time()
        with _LOCK, _connect() as conn:
            conn.execute(
                "INSERT INTO jobs(id,kind,status,progress,message,request,result,error,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (job_id, kind, "queued", 0.0, "queued", json.dumps(request), "{}", "", now, now),
            )
        return job_id

    def update(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "message", "result", "error", "cancel_requested"}
        values = {k: v for k, v in fields.items() if k in allowed}
        if "result" in values and not isinstance(values["result"], str):
            values["result"] = json.dumps(values["result"], ensure_ascii=False)
        values["updated_at"] = time.time()
        assignments = ",".join(f"{key}=?" for key in values)
        with _LOCK, _connect() as conn:
            conn.execute(f"UPDATE jobs SET {assignments} WHERE id=?", (*values.values(), job_id))

    def get(self, job_id: str) -> dict | None:
        with _connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["request"] = json.loads(data["request"] or "{}")
        data["result"] = json.loads(data["result"] or "{}")
        data["cancel_requested"] = bool(data["cancel_requested"])
        return data

    def list(self, limit: int = 50) -> list[dict]:
        with _connect() as conn:
            ids = conn.execute("SELECT id FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [job for row in ids if (job := self.get(row["id"]))]

    def cancelled(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job["cancel_requested"])


def experiment_manifest(config: dict, dataset_hash: str, seed: int = 42) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
            text=True, timeout=2, check=False,
        ).stdout.strip()
    except Exception:
        commit = ""
    packages = {}
    for package in ("fastapi", "uvicorn", "faiss-cpu", "sentence-transformers", "torch", "scikit-optimize"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    gpu = ""
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "run_id": uuid.uuid4().hex,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu,
        "packages": packages,
        "seed": seed,
        "dataset_hash": dataset_hash,
        "config": config,
    }


CACHE = PersistentCache()
JOBS = JobStore()
