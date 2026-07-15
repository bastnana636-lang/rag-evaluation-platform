"""
RAG Evaluation Platform — Centralized Configuration
====================================================
Loads from config/settings.yaml, .env, and environment variables.
"""

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic_settings import BaseSettings
from loguru import logger

# ── Project root ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Prevent huggingface_hub from making network calls ─────────
# All models are cached locally; network checks break on unstable connections.
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class Settings(BaseSettings):
    """Application settings loaded from YAML + environment variables."""

    # --- Runtime ---
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["critical", "error", "warning", "info", "debug", "trace"] = "info"
    open_browser: bool = True

    # --- LLM ---
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    deepseek_judge_model: str = ""
    llm_max_retries: int = 3
    llm_input_cost_per_million: float = 0.0
    llm_output_cost_per_million: float = 0.0
    llm_max_context_chars: int = 30000

    # --- Embedding ---
    default_embedding_model: str = "bge-m3"

    # --- Reranker ---
    default_reranker_model: str = "bge-reranker-v2-m3"

    # --- Chunking ---
    default_chunk_size: int = 512
    default_chunk_overlap: int = 50

    # --- Retrieval ---
    default_top_k: int = 5
    max_top_k: int = 20
    max_fetch_k: int = 100

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    proxy_headers: bool = True
    forwarded_allow_ips: str = "127.0.0.1"

    # --- Paths ---
    documents_path: str = "agent_docs"
    testset_path: str = "data/testset"
    results_path: str = "data/results"
    vector_store_path: str = "data/vector_store"

    model_config = {
        "env_file": PROJECT_ROOT / ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    @property
    def cors_origin_list(self) -> list[str]:
        """Return normalized origins from the comma-separated setting."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def _load_yaml_config() -> dict[str, Any]:
    """Load YAML config, merging into a flat dict."""
    yaml_path = PROJECT_ROOT / "config" / "settings.yaml"
    if not yaml_path.exists():
        logger.warning(f"YAML config not found at {yaml_path}")
        return {}
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Singleton settings
_settings: Optional[Settings] = None
_yaml_config: Optional[dict] = None


def get_settings() -> Settings:
    """Get application settings (singleton)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_yaml_config() -> dict:
    """Get the parsed YAML configuration."""
    global _yaml_config
    if _yaml_config is None:
        _yaml_config = _load_yaml_config()
    return _yaml_config


def get_llm_config() -> dict:
    """Get LLM configuration."""
    settings = get_settings()
    yaml_cfg = get_yaml_config().get("llm", {})
    return {
        "api_key": settings.deepseek_api_key,
        "base_url": settings.deepseek_base_url,
        "model": settings.deepseek_model,
        "temperature": yaml_cfg.get("temperature", 0.1),
        "max_tokens": yaml_cfg.get("max_tokens", 2048),
        "max_retries": settings.llm_max_retries,
        "input_cost_per_million": settings.llm_input_cost_per_million,
        "output_cost_per_million": settings.llm_output_cost_per_million,
        "max_context_chars": settings.llm_max_context_chars,
    }


def get_embedding_config(model_name: str | None = None) -> dict:
    """Get embedding configuration for a specific model."""
    settings = get_settings()
    yaml_cfg = get_yaml_config().get("embedding", {})
    models = yaml_cfg.get("models", {})
    model_name = model_name or settings.default_embedding_model

    model_info = models.get(model_name, {})
    return {
        "model_name": model_name,
        "provider": model_info.get("provider", ""),
        "dimension": model_info.get("dimension", 1024),
    }


def get_chunking_config() -> dict:
    """Get chunking configuration."""
    settings = get_settings()
    yaml_cfg = get_yaml_config().get("chunking", {})
    return {
        "chunk_size": settings.default_chunk_size,
        "chunk_overlap": settings.default_chunk_overlap,
        "experiment_sizes": yaml_cfg.get("experiment_sizes", [256, 512, 1024]),
    }


def get_retrieval_config() -> dict:
    """Get retrieval configuration."""
    settings = get_settings()
    yaml_cfg = get_yaml_config().get("retrieval", {})
    return {
        "top_k": settings.default_top_k,
        "max_top_k": settings.max_top_k,
        "max_fetch_k": settings.max_fetch_k,
        "similarity_metric": yaml_cfg.get("similarity_metric", "cosine"),
    }


def get_evaluation_config() -> dict:
    """Get evaluation configuration."""
    yaml_cfg = get_yaml_config().get("evaluation", {})
    return {
        "metrics": yaml_cfg.get("metrics", ["exact_match", "f1_score"]),
        "ragas_metrics": yaml_cfg.get(
            "ragas_metrics",
            ["faithfulness", "context_precision", "answer_relevancy"],
        ),
    }


def resolve_path(relative_path: str) -> Path:
    """Resolve a project-relative path to absolute."""
    return PROJECT_ROOT / relative_path
